//! Unit tests for [`Layer`](super::Layer) compositing, live-at-rest, morphs,
//! warps, tiling, and stack footprint.

use super::*;
use crate::test_support::Harness;
use iced::widget::{button, column, row, scrollable, space};
use iced_animate::widget::shape;
use iced_core::Color;
use iced_core::time::Instant;

#[derive(Debug, Clone, PartialEq)]
enum Message {
    Go,
}

/// A composited texture is a rectangle unless it is told otherwise:
/// nothing in iced rounds a raster image on the software backend, and
/// the wgpu composite draws an unmasked quad. Without this a rounded
/// card shows square corners wherever a `Cached` sits on it.
#[test]
fn a_border_radius_cuts_the_corners_off_the_composite() {
    let red = Color::from_rgb(1.0, 0.0, 0.0);
    let element: crate::Element<'_, ()> = Layer::with_cache(
        TextureCache::new(),
        shape().width(40.0).height(40.0).fill(red),
    )
    .border_radius(12.0)
    .into();

    let mut harness = Harness::new(Size::new(60.0, 60.0), element);
    harness.redraw(Instant::now());
    let shot = harness.screenshot(1.0);

    // The window is white; the square is red and starts at the origin.
    assert_eq!(
        shot.pixel(0, 0),
        [255, 255, 255, 255],
        "the corner should be cut away"
    );
    assert_eq!(&shot.pixel(20, 20)[..3], &[255, 0, 0], "the centre stays");
    assert_eq!(
        &shot.pixel(20, 1)[..3],
        &[255, 0, 0],
        "an edge middle stays"
    );
}

#[test]
fn without_a_radius_the_composite_keeps_its_corners() {
    // The falsification of the test above: the same square, square.
    let red = Color::from_rgb(1.0, 0.0, 0.0);
    let element: crate::Element<'_, ()> = Layer::with_cache(
        TextureCache::new(),
        shape().width(40.0).height(40.0).fill(red),
    )
    .into();

    let mut harness = Harness::new(Size::new(60.0, 60.0), element);
    harness.redraw(Instant::now());
    let shot = harness.screenshot(1.0);

    assert_eq!(&shot.pixel(0, 0)[..3], &[255, 0, 0]);
}

fn square<'a, M: 'a>(color: Color) -> crate::Element<'a, M> {
    shape().width(40.0).height(20.0).fill(color).into()
}

#[test]
fn a_translated_cache_reaches_the_compositor_tier_and_costs_no_relayout() {
    use iced_animate::curves::SMOOTH;
    use iced_animate::{Motion, key};
    use std::time::Duration;

    let motion = Motion::new();
    let key = key!();
    let _ = motion.to(key, SMOOTH, Vector::ZERO);
    let offset = motion.to(key, SMOOTH, Vector::new(64.0, 0.0));

    // The builder marks the tier: the value goes straight to the
    // compositor, so nothing below has to be measured or drawn again.
    let _: crate::Element<'_, ()> =
        Layer::with_cache(TextureCache::new(), square::<()>(Color::BLACK))
            .translate(offset.clone())
            .into();
    assert_eq!(offset.tier(), Some(Tier::Composite));

    let status = motion.tick(Instant::now() + Duration::from_millis(16));
    assert!(status.animating, "the offset is still moving");
    assert!(
        !status.layout_invalid,
        "a composited offset must not drag a relayout along"
    );
}

#[test]
fn clicking_cached_content_invalidates_but_idle_redraws_do_not() {
    let cache = TextureCache::new();
    let mut harness = Harness::new(
        Size::new(300.0, 200.0),
        column![Layer::with_cache(
            cache.clone(),
            button("go").on_press(Message::Go)
        )]
        .width(Length::Fill),
    );
    let now = Instant::now();

    // A fresh cache starts invalidated; the first frame consumes it.
    harness.frame(now);
    assert_eq!(cache.record_count(), 1);
    harness.frame(now);
    assert!(!cache.is_invalidated(), "an idle frame must not re-record");
    assert_eq!(cache.record_count(), 1);

    // A click is captured and publishes a message: re-record.
    harness.click("go");
    assert!(cache.is_invalidated(), "a captured click must re-record");

    // Next redraw: the cursor now rests on the button, so its
    // `mouse_interaction` flipped `None -> Pointer` (hover appearance
    // changed): activity. Then one trailing re-record, then quiet.
    let mut sequence = Vec::new();
    for _ in 0..4 {
        harness.frame(now);
        sequence.push(cache.record_count());
    }
    assert_eq!(sequence, vec![2, 3, 3, 3]);
    assert_eq!(harness.into_messages(), vec![Message::Go]);
}

/// Changed in M3: a member layer is not in its parent's texture, so its
/// invalidation re-records it alone.
#[test]
fn an_inner_cache_invalidation_re_records_only_the_inner() {
    let outer = TextureCache::new();
    let inner = TextureCache::new();
    let inner_el: crate::Element<'_, Message> =
        Layer::with_cache(inner.clone(), button("go").on_press(Message::Go)).into();
    let mut harness = Harness::new(
        Size::new(300.0, 200.0),
        column![Layer::with_cache(outer.clone(), column![inner_el])].width(Length::Fill),
    );
    let now = Instant::now();

    harness.frame(now);
    harness.frame(now);
    assert_eq!(
        (outer.record_count(), inner.record_count()),
        (1, 1),
        "idle: nothing"
    );

    harness.click("go");
    assert!(inner.is_invalidated(), "the click re-records the inner");
    assert!(outer.is_invalidated(), "…and therefore the outer");

    // Let the hover-change + trailing frames settle.
    for _ in 0..5 {
        harness.frame(now);
    }
    let settled = (outer.record_count(), inner.record_count());
    harness.frame(now);
    assert_eq!(
        (outer.record_count(), inner.record_count()),
        settled,
        "settled"
    );

    // An explicit inner invalidation (as an app would do in `update`)
    // re-records the inner, and leaves the outer's texture alone.
    inner.invalidate();
    harness.frame(now);
    assert_eq!(
        (outer.record_count(), inner.record_count()),
        (settled.0, settled.1 + 1),
        "explicit inner invalidate re-records the inner only"
    );
}

#[test]
fn a_hidden_inner_cache_does_not_keep_its_ancestors_invalidated() {
    let outer = TextureCache::new();
    let inner = TextureCache::new();
    let inner_el: crate::Element<'_, ()> = Layer::with_cache(inner.clone(), square(Color::BLACK))
        .opacity(0.0)
        .into();
    let mut harness = Harness::new(
        Size::new(100.0, 100.0),
        Layer::with_cache(outer.clone(), column![inner_el]),
    );
    let now = Instant::now();

    harness.frame(now);
    assert!(
        inner.is_invalidated(),
        "never drawn: its flag stays pending"
    );
    assert_eq!(inner.record_count(), 0);
    assert_eq!(outer.record_count(), 1);

    harness.frame(now);
    harness.frame(now);
    assert!(
        !outer.is_invalidated(),
        "a hidden inner must not re-invalidate the outer every frame"
    );
    assert_eq!(outer.record_count(), 1);
}

#[test]
fn fully_transparent_content_is_neither_recorded_nor_drawn() {
    let cache = TextureCache::new();
    let red: crate::Element<'_, ()> = square(Color::from_rgb(1.0, 0.0, 0.0));
    let mut harness = Harness::new(
        Size::new(60.0, 40.0),
        Layer::with_cache(cache.clone(), red).opacity(0.0),
    );
    harness.redraw(Instant::now());
    let shot = harness.screenshot(1.0);
    assert_eq!(cache.record_count(), 0);
    assert_eq!(&shot.pixel(10, 10)[..3], &[255, 255, 255]);
}

#[test]
fn auto_invalidate_off_ignores_events_but_not_size_changes() {
    let cache = TextureCache::new();
    let build = |wide: bool| -> crate::Element<'_, Message> {
        let content = row![
            button("go").on_press(Message::Go),
            space().width(if wide { 80.0 } else { 0.0 })
        ];
        column![Layer::with_cache(cache.clone(), content).auto_invalidate(false)]
            .width(Length::Fill)
            .into()
    };
    let mut harness = Harness::new(Size::new(300.0, 200.0), build(false));
    let now = Instant::now();
    harness.frame(now);
    assert_eq!(cache.record_count(), 1);

    harness.click("go");
    for _ in 0..3 {
        harness.frame(now);
    }
    assert_eq!(cache.record_count(), 1, "events no longer re-record");

    let mut harness = harness.rebuild(build(true));
    harness.frame(now);
    assert_eq!(
        cache.record_count(),
        2,
        "a size change still does (renderer level)"
    );
    assert_eq!(harness.into_messages(), vec![Message::Go]);
}

#[test]
fn collapsed_content_is_not_clickable_where_it_used_to_be() {
    use iced::widget::container;

    let cache = TextureCache::new();
    let build = |progress: f32| -> crate::Element<'_, Message> {
        container(
            Layer::with_cache(cache.clone(), button("go").on_press(Message::Go))
                .genie(progress, GenieShape::default()),
        )
        .padding(20.0)
        .into()
    };

    // Fully collapsed into its top-left corner: the button is gone,
    // and so is its hit box.
    let mut harness = Harness::new(Size::new(200.0, 100.0), build(0.0));
    let now = Instant::now();
    harness.frame(now);
    harness.click("go");
    assert_eq!(harness.into_messages(), vec![]);

    // Half way, the software backend draws the button at half size
    // about its top-left corner: its old centre is outside the picture,
    // and the picture's centre is the button's.
    let mut harness = Harness::new(Size::new(200.0, 100.0), build(0.5));
    harness.frame(now);
    let mut find = iced_test::selector::Selector::find("go");
    harness.operate(&mut find);
    let iced_core::widget::operation::Outcome::Some(Some(target)) = find.finish() else {
        panic!("no button on screen")
    };
    let bounds = target.visible_bounds().expect("the text is visible");
    harness.click_at(bounds.center());
    harness.click_at(Point::new(
        bounds.x + bounds.width * 0.25,
        bounds.y + bounds.height * 0.25,
    ));
    assert_eq!(harness.into_messages(), vec![Message::Go]);

    // Open, everything is where it was.
    let mut harness = Harness::new(Size::new(200.0, 100.0), build(1.0));
    harness.frame(now);
    harness.click("go");
    assert_eq!(harness.into_messages(), vec![Message::Go]);
}

/// Under perspective the pointer reaches the
/// content only where it is drawn, in front of the cut at the eye's
/// plane — not wherever the inverse map lands inside it. The review's
/// map, whose cut runs diagonally across what the composite covers.
#[test]
fn content_past_the_cut_at_the_eyes_plane_is_not_clickable() {
    use crate::transform::{Matrix3d, TransformList, TransformOrigin};
    use iced::widget::mouse_area;

    let h = Matrix3d::new([
        1e-4, 1e-4, 0.0, -1.0, //
        -1e-4, 1e-4, 0.0, 0.0, //
        0.0, 0.0, 1.0, 0.0, //
        0.0, 0.0, 0.0, 1.0,
    ]);
    let cache = TextureCache::new();
    let build = || -> crate::Element<'_, Message> {
        Layer::with_cache(
            cache.clone(),
            mouse_area(shape().width(2.0).height(2.0).fill(Color::BLACK)).on_press(Message::Go),
        )
        .transform(TransformList::new().matrix_3d(h))
        .transform_origin(TransformOrigin::TOP_LEFT)
        .into()
    };
    // The content at the origin, drawn as its texture with two pixels
    // of padding.
    let flat = Transform::from(h).flatten();
    let content = Rectangle::new(Point::ORIGIN, Size::new(2.0, 2.0));
    let texture = content.expand(BLEED as f32);
    let inverse = flat.inverse().expect("invertible");
    let on_content = |p: Point| {
        inverse
            .map_point(p)
            .is_some_and(|local| content.shrink(0.25).contains(local))
    };
    let pixels =
        (2..98).flat_map(|y| (2..98).map(move |x| Point::new(x as f32 + 0.5, y as f32 + 0.5)));
    let shown = pixels
        .clone()
        .find(|p| on_content(*p) && flat.is_in_front(texture, *p))
        .expect("a pixel showing the content");
    let past = pixels
        .filter(|p| on_content(*p) && !flat.is_in_front(texture, *p))
        .find(|p| {
            // Well past the cut, not on its edge.
            [(-2.0, 0.0), (2.0, 0.0), (0.0, -2.0), (0.0, 2.0)]
                .iter()
                .all(|(dx, dy)| !flat.is_in_front(texture, Point::new(p.x + dx, p.y + dy)))
        })
        .expect("a pixel past the cut over the content");

    for (point, expected) in [(past, vec![]), (shown, vec![Message::Go])] {
        let mut harness = Harness::new(Size::new(100.0, 100.0), build());
        harness.frame(Instant::now());
        harness.click_at(point);
        assert_eq!(harness.into_messages(), expected, "{point:?}");
    }
}

const RED_: Color = Color::from_rgb(1.0, 0.0, 0.0);
const BLUE_: Color = Color::from_rgb(0.0, 0.0, 1.0);

fn block<'a, M: 'a>(size: f32, color: Color) -> crate::Element<'a, M> {
    shape().width(size).height(size).fill(color).into()
}

/// A parent layer: a blue 100×40 band, with a red 20×20 member layer
/// laid out over its left end, moved right by `dx`.
fn parent_and_member<'a>(
    outer: &TextureCache,
    inner: &TextureCache,
    dx: f32,
) -> crate::Element<'a, ()> {
    Layer::with_cache(
        outer.clone(),
        crate::stack![
            shape().width(100.0).height(40.0).fill(BLUE_),
            Layer::with_cache(inner.clone(), block::<()>(20.0, RED_))
                .translate(Vector::new(dx, 0.0)),
        ],
    )
    .into()
}

/// M3: a layer's texture holds its own plane only, so moving a member
/// re-records neither texture; the member is drawn where it went.
#[test]
fn a_member_layer_moves_without_re_recording_anything() {
    let (outer, inner) = (TextureCache::new(), TextureCache::new());
    let mut harness = Harness::new(
        Size::new(120.0, 40.0),
        parent_and_member(&outer, &inner, 0.0),
    );
    let now = Instant::now();
    harness.frame(now);
    harness.frame(now);
    assert_eq!((outer.record_count(), inner.record_count()), (1, 1));
    let shot = harness.screenshot(1.0);
    assert_eq!(&shot.pixel(10, 10)[..3], &[255, 0, 0]);

    let mut harness = harness.rebuild(parent_and_member(&outer, &inner, 50.0));
    for _ in 0..3 {
        harness.frame(now);
    }
    assert_eq!(
        (outer.record_count(), inner.record_count()),
        (1, 1),
        "a move re-records nothing"
    );
    let shot = harness.screenshot(1.0);
    assert_eq!(&shot.pixel(60, 10)[..3], &[255, 0, 0], "the member moved");
    assert_eq!(
        &shot.pixel(10, 10)[..3],
        &[0, 0, 255],
        "the parent's plane shows"
    );
}

/// M3: membership lives in the layer tree, not in a recording: frame
/// after frame with the parent's texture reused, the member is drawn.
#[test]
fn a_member_is_drawn_while_its_parents_texture_is_reused() {
    let (outer, inner) = (TextureCache::new(), TextureCache::new());
    let mut harness = Harness::new(
        Size::new(120.0, 40.0),
        parent_and_member(&outer, &inner, 30.0),
    );
    let now = Instant::now();
    for _ in 0..4 {
        harness.frame(now);
        let shot = harness.screenshot(1.0);
        assert_eq!(&shot.pixel(40, 10)[..3], &[255, 0, 0]);
    }
    assert_eq!(outer.record_count(), 1);
}

/// M3, a deliberate change of paint order: a member is composited after
/// its parent's whole plane — CSS's order for a transformed box — so the
/// parent's content drawn after it in the tree lies beneath it.
#[test]
fn a_member_is_drawn_over_its_parents_whole_plane() {
    let (outer, inner) = (TextureCache::new(), TextureCache::new());
    let view = Layer::with_cache(
        outer.clone(),
        crate::stack![
            Layer::with_cache(inner.clone(), block::<()>(40.0, RED_)),
            block::<()>(40.0, BLUE_),
        ],
    );
    let mut harness = Harness::new(Size::new(60.0, 60.0), view);
    harness.frame(Instant::now());
    let shot = harness.screenshot(1.0);
    assert_eq!(&shot.pixel(20, 20)[..3], &[255, 0, 0]);
}

/// M3: a fading parent groups its members with its own plane in its
/// surface; moving a member re-composites the surface but re-records
/// neither texture, and the member shows faded with the parent.
#[test]
fn a_group_surface_is_re_composited_not_re_recorded() {
    let (outer, inner) = (TextureCache::new(), TextureCache::new());
    let view = |dx: f32| -> crate::Element<'_, ()> {
        Layer::with_cache(
            outer.clone(),
            crate::stack![
                shape().width(100.0).height(40.0).fill(BLUE_),
                Layer::with_cache(inner.clone(), block::<()>(20.0, RED_))
                    .translate(Vector::new(dx, 0.0)),
            ],
        )
        .opacity(0.5)
        .into()
    };
    let mut harness = Harness::new(Size::new(120.0, 40.0), view(0.0));
    let now = Instant::now();
    harness.frame(now);
    let mut harness = harness.rebuild(view(50.0));
    for _ in 0..3 {
        harness.frame(now);
    }
    assert_eq!((outer.record_count(), inner.record_count()), (1, 1));
    let shot = harness.screenshot(1.0);
    let member = shot.pixel(60, 10);
    // Red at half opacity over white: one blend of the group, not red
    // over half-blue.
    assert!(
        member[0] > 250 && (120..136).contains(&member[1]),
        "{member:?}"
    );
    let plane = shot.pixel(10, 10);
    assert!(
        plane[2] > 250 && (120..136).contains(&plane[0]),
        "{plane:?}"
    );
}

/// M3: under a map iced cannot draw (a rotation), members are composited
/// with the parent's plane through its surface: they turn with it.
#[test]
fn a_member_turns_with_its_parent() {
    use crate::transform::TransformList;
    let (outer, inner) = (TextureCache::new(), TextureCache::new());
    let view = Layer::with_cache(
        outer.clone(),
        crate::stack![
            shape().width(60.0).height(60.0).fill(BLUE_),
            iced::widget::container(Layer::with_cache(inner.clone(), block::<()>(20.0, RED_)))
                .padding(iced::Padding::default().left(40.0)),
        ],
    )
    .transform(TransformList::new().rotate(iced_core::Degrees(90.0)));
    let mut harness = Harness::new(Size::new(60.0, 60.0), view);
    harness.frame(Instant::now());
    let shot = harness.screenshot(1.0);
    // The member's top-right corner (40..60, 0..20) turns a quarter
    // clockwise about the centre to the bottom-right (40..60, 40..60).
    assert_eq!(&shot.pixel(50, 50)[..3], &[255, 0, 0]);
    assert_eq!(&shot.pixel(50, 10)[..3], &[0, 0, 255]);
}

/// A content stack sliding inside a layer only re-composites: the slide
/// is a translation retained on each page's node, so no layer draws its
/// content again once the pages are recorded.
#[test]
fn a_fixed_layout_pager_slides_inside_a_layer_without_traversing_anything() {
    use iced::widget::text;
    use iced_animate::Motion;
    use std::time::Duration;

    let motion = Motion::new();
    let outer = TextureCache::new();
    let build = |current: usize| -> crate::Element<'_, ()> {
        let pages = crate::pager([text("first"), text("second")])
            .fixed_layout(true)
            .current(current)
            .motion(motion.clone())
            .width(200.0);
        motion.host(Layer::with_cache(outer.clone(), pages)).into()
    };
    let mut harness = Harness::new(Size::new(300.0, 100.0), build(0));
    let start = Instant::now();
    harness.frame(start);
    harness.frame(start);
    let mut harness = harness.rebuild(build(1));
    // The first frames of the slide record the pages that leave live
    // drawing; from then on nothing is drawn but composites.
    let mut frame = 0;
    for _ in 0..3 {
        frame += 1;
        harness.frame(start + Duration::from_millis(16 * frame));
    }
    let before = TRAVERSALS.with(Cell::get);
    for _ in 0..6 {
        frame += 1;
        harness.frame(start + Duration::from_millis(16 * frame));
    }
    assert_eq!(
        TRAVERSALS.with(Cell::get) - before,
        0,
        "content drawn during the slide"
    );
}

/// Red on the left half, blue on the right: 100 by 50 at the origin.
fn halves<'a>() -> crate::Element<'a, Message> {
    row![
        shape()
            .width(50.0)
            .height(50.0)
            .fill(Color::from_rgb(1.0, 0.0, 0.0)),
        shape()
            .width(50.0)
            .height(50.0)
            .fill(Color::from_rgb(0.0, 0.0, 1.0)),
    ]
    .into()
}

const SQUARE: crate::Morph = crate::Morph {
    target: Rectangle {
        x: 150.0,
        y: 10.0,
        width: 20.0,
        height: 20.0,
    },
    radius: 0.0,
    target_radius: 0.0,
};

#[test]
fn a_morph_at_rest_draws_the_content_where_it_is() {
    let cache = TextureCache::new();
    let mut harness = Harness::new(
        Size::new(200.0, 60.0),
        Layer::with_cache(cache.clone(), halves()).morph(1.0, SQUARE),
    );
    harness.frame(Instant::now());
    let shot = harness.screenshot(1.0);

    assert_eq!(&shot.pixel(20, 20)[..3], &[255, 0, 0]);
    assert_eq!(&shot.pixel(80, 20)[..3], &[0, 0, 255]);
    assert_eq!(&shot.pixel(160, 20)[..3], &[255, 255, 255]);
}

#[test]
fn a_morphed_layer_covers_its_target_without_stretching() {
    let cache = TextureCache::new();
    let mut harness = Harness::new(
        Size::new(200.0, 60.0),
        Layer::with_cache(cache.clone(), halves()).morph(0.0, SQUARE),
    );
    harness.frame(Instant::now());
    let shot = harness.screenshot(1.0);

    // A square over 2:1 content: the height decides the scale, so the
    // middle half of the content fills it — red on its left, blue on
    // its right — and the outer quarters are cut away.
    assert_eq!(&shot.pixel(153, 20)[..3], &[255, 0, 0], "left of centre");
    assert_eq!(&shot.pixel(167, 20)[..3], &[0, 0, 255], "right of centre");
    assert_eq!(&shot.pixel(145, 20)[..3], &[255, 255, 255], "cut left");
    assert_eq!(&shot.pixel(175, 20)[..3], &[255, 255, 255], "cut right");
    assert_eq!(&shot.pixel(20, 20)[..3], &[255, 255, 255], "gone from home");
    assert_eq!(cache.record_count(), 1, "composited, not re-recorded");
}

#[test]
fn a_morphed_layer_is_clicked_where_it_is_drawn() {
    let build = |cache: &TextureCache| -> crate::Element<'_, Message> {
        Layer::with_cache(
            cache.clone(),
            button("go").on_press(Message::Go).width(100.0).height(50.0),
        )
        .morph(0.0, SQUARE)
        .into()
    };

    let cache = TextureCache::new();
    let mut harness = Harness::new(Size::new(200.0, 60.0), build(&cache));
    harness.frame(Instant::now());
    harness.click_at(Point::new(20.0, 20.0));
    assert_eq!(harness.into_messages(), vec![], "not where it was laid out");

    let mut harness = Harness::new(Size::new(200.0, 60.0), build(&cache));
    harness.frame(Instant::now());
    harness.click_at(SQUARE.target.center());
    assert_eq!(
        harness.into_messages(),
        vec![Message::Go],
        "where it is drawn"
    );
}

#[test]
fn a_dpi_change_re_records_once() {
    let cache = TextureCache::new();
    let mut harness = Harness::new(
        Size::new(100.0, 50.0),
        Layer::with_cache(cache.clone(), square::<()>(Color::BLACK)),
    );
    let now = Instant::now();
    harness.frame(now);
    harness.frame(now);
    assert_eq!(cache.record_count(), 1, "same scale: reused");

    // Presenting at 2x moves the renderer's scale factor for the next frame.
    let _ = harness.screenshot(2.0);
    harness.frame(now);
    assert_eq!(cache.record_count(), 2, "the scale changed: one re-record");
    harness.frame(now);
    assert_eq!(cache.record_count(), 2);
}

#[test]
fn layout_only_snap_records_once_and_draws() {
    use iced::widget::container;
    let cache = TextureCache::new();
    let red: crate::Element<'_, ()> = square(Color::from_rgb(1.0, 0.0, 0.0));
    let mut harness = Harness::new(
        Size::new(100.0, 60.0),
        container(Layer::with_cache(cache.clone(), red).pixel_snap(PixelSnap::LayoutOnly))
            .padding(10.3),
    );
    harness.redraw(Instant::now());
    let shot = harness.screenshot(1.0);
    assert_eq!(cache.record_count(), 1);
    assert_eq!(&shot.pixel(30, 20)[..3], &[255, 0, 0]);
    assert_eq!(&shot.pixel(5, 5)[..3], &[255, 255, 255]);
    // The layout origin 10.3 is snapped to 10: the left edge column is
    // fully covered (a fractional composite would blend it) and nothing
    // spills onto column 9.
    assert_eq!(&shot.pixel(10, 20)[..3], &[255, 0, 0], "snapped edge");
    assert_eq!(&shot.pixel(9, 20)[..3], &[255, 255, 255]);
}

const RED: Color = Color::from_rgb(1.0, 0.0, 0.0);
const BLUE: Color = Color::from_rgb(0.0, 0.0, 1.0);

/// Runs `harness` for `frames` frames of 16 ms from `*clock`.
fn run<M>(harness: &mut Harness<'_, M>, clock: &mut Instant, frames: usize) {
    for _ in 0..frames {
        *clock += std::time::Duration::from_millis(16);
        harness.frame(*clock);
    }
}

#[test]
fn live_at_rest_draws_in_place_without_recording() {
    let cache = TextureCache::new();
    let content = row![
        space().width(10.0),
        Layer::with_cache(cache.clone(), square::<()>(RED)).live_at_rest(true)
    ];
    let mut harness = Harness::new(Size::new(100.0, 40.0), content);
    harness.frame(Instant::now());
    let shot = harness.screenshot(1.0);
    assert_eq!(cache.record_count(), 0, "nothing was recorded at rest");
    assert_eq!(&shot.pixel(20, 10)[..3], &[255, 0, 0], "drawn in place");
    assert_eq!(&shot.pixel(5, 10)[..3], &[255, 255, 255]);
}

/// Drawn live there is no texture to cut: a rounded layer would come
/// out square at rest and round again the moment it moved.
#[test]
fn live_at_rest_still_records_a_layer_with_corners() {
    let cache = TextureCache::new();
    let element: crate::Element<'_, ()> =
        Layer::with_cache(cache.clone(), shape().width(40.0).height(40.0).fill(RED))
            .border_radius(12.0)
            .live_at_rest(true)
            .into();
    let mut harness = Harness::new(Size::new(60.0, 60.0), element);
    harness.frame(Instant::now());
    let shot = harness.screenshot(1.0);
    assert_eq!(cache.record_count(), 1, "recorded to be cut");
    assert_eq!(shot.pixel(0, 0), [255, 255, 255, 255], "the corner is cut");
    assert_eq!(&shot.pixel(20, 20)[..3], &[255, 0, 0]);
}

#[test]
fn without_live_at_rest_a_resting_layer_still_records() {
    let cache = TextureCache::new();
    let mut harness = Harness::new(
        Size::new(100.0, 40.0),
        Layer::with_cache(cache.clone(), square::<()>(RED)),
    );
    harness.frame(Instant::now());
    assert_eq!(cache.record_count(), 1, "the default is unchanged");
}

/// Changed in M3: a genie is the member's own composite, so the layer
/// around it never re-records while it runs.
#[test]
fn a_genie_inside_another_layer_never_re_records_the_outer() {
    use iced_animate::curves::SMOOTH;
    use iced_animate::{Motion, MotionKey};

    let motion = Motion::new();
    let outer = TextureCache::new();
    let inner = TextureCache::new();
    let progress = motion.enter(MotionKey::unique(), SMOOTH, 1.0_f32, 0.0);
    let root = motion.host(Layer::with_cache(
        outer.clone(),
        Layer::with_cache(inner.clone(), square::<()>(RED))
            .genie(progress.clone(), GenieShape::default()),
    ));
    let mut harness = Harness::new(Size::new(100.0, 40.0), root);
    let mut clock = Instant::now();
    run(&mut harness, &mut clock, 3);
    let early = outer.record_count();
    run(&mut harness, &mut clock, 300);
    assert!(!progress.is_animating(), "the genie has collapsed");
    assert_eq!(outer.record_count(), early, "the outer never re-records");
    let shot = harness.screenshot(1.0);
    assert_eq!(
        &shot.pixel(10, 10)[..3],
        &[255, 255, 255],
        "the collapsed genie is gone"
    );
}

#[test]
fn live_at_rest_records_only_while_moving() {
    use iced_animate::curves::SMOOTH;
    use iced_animate::{Motion, MotionKey};

    let motion = Motion::new();
    let cache = TextureCache::new();
    let offset = motion.enter(
        MotionKey::unique(),
        SMOOTH,
        Vector::ZERO,
        Vector::new(30.0, 0.0),
    );
    let root = motion.host(
        Layer::with_cache(cache.clone(), square::<()>(RED))
            .translate(offset.clone())
            .live_at_rest(true),
    );
    let mut harness = Harness::new(Size::new(100.0, 40.0), root);
    let mut clock = Instant::now();
    run(&mut harness, &mut clock, 3);
    assert!(cache.record_count() > 0, "a moving layer is a texture");

    run(&mut harness, &mut clock, 300);
    assert!(!offset.is_animating(), "the slide has arrived");
    let settled = cache.record_count();
    run(&mut harness, &mut clock, 3);
    assert_eq!(cache.record_count(), settled, "at rest it draws live");
    let shot = harness.screenshot(1.0);
    assert_eq!(&shot.pixel(35, 10)[..3], &[255, 0, 0], "at its rest offset");
    assert_eq!(&shot.pixel(5, 10)[..3], &[255, 255, 255]);
}

#[test]
fn a_layer_that_starts_moving_records_what_it_shows_now() {
    // One cache across two slides, the content changed in between while
    // it drew live: the second slide must not bring back the first
    // slide's picture.
    use iced_animate::curves::SMOOTH;
    use iced_animate::{Motion, MotionKey};

    let motion = Motion::new();
    let cache = TextureCache::new();
    let first = motion.enter(
        MotionKey::unique(),
        SMOOTH,
        Vector::new(30.0, 0.0),
        Vector::ZERO,
    );
    let build = |color: Color, offset: Anim<Vector>| -> crate::Element<'_, ()> {
        motion
            .host(
                Layer::with_cache(cache.clone(), square::<()>(color))
                    .translate(offset)
                    .live_at_rest(true),
            )
            .into()
    };
    let mut harness = Harness::new(Size::new(100.0, 40.0), build(RED, first.clone()));
    let mut clock = Instant::now();
    run(&mut harness, &mut clock, 300);
    assert!(!first.is_animating(), "the first slide has arrived");

    // At rest the content changes, then a second slide starts.
    let mut harness = harness.rebuild(build(BLUE, first));
    run(&mut harness, &mut clock, 2);
    // Declared at the test's clock (which runs ahead of real time), so
    // the next frames are its first 16 ms steps.
    iced_animate::testing::declare_at(&motion, Some(clock));
    let second = motion.enter(
        MotionKey::unique(),
        SMOOTH,
        Vector::ZERO,
        Vector::new(30.0, 0.0),
    );
    let mut harness = harness.rebuild(build(BLUE, second.clone()));
    run(&mut harness, &mut clock, 2);
    assert!(second.is_animating(), "the second slide is under way");
    let shot = harness.screenshot(1.0);
    assert_eq!(&shot.pixel(20, 10)[..3], &[0, 0, 255], "the new content");
}

#[test]
fn turning_live_at_rest_off_records_what_it_shows_now() {
    // One retained tree: recorded red, then drawn live while the content
    // turned blue, then live drawing switched off. Switching the option
    // off leaves live drawing too, so the red texture must not return.
    let cache = TextureCache::new();
    let build = |color: Color, live: bool| -> crate::Element<'_, ()> {
        Layer::with_cache(cache.clone(), square::<()>(color))
            .live_at_rest(live)
            .into()
    };
    let mut harness = Harness::new(Size::new(100.0, 40.0), build(RED, false));
    let mut clock = Instant::now();
    run(&mut harness, &mut clock, 2);
    assert_eq!(cache.record_count(), 1, "the red content is recorded");

    let mut harness = harness.rebuild(build(BLUE, true));
    run(&mut harness, &mut clock, 2);
    let mut harness = harness.rebuild(build(BLUE, false));
    run(&mut harness, &mut clock, 2);
    let shot = harness.screenshot(1.0);
    assert_eq!(&shot.pixel(10, 10)[..3], &[0, 0, 255], "the new content");
}

#[test]
fn the_first_frame_is_at_rest_so_supersample_in_motion_records_once() {
    use iced::widget::container;
    let cache = TextureCache::new();
    let mut harness = Harness::new(
        Size::new(100.0, 60.0),
        container(
            Layer::with_cache(cache.clone(), square::<()>(Color::BLACK))
                .supersample_in_motion(true),
        )
        .padding(10.3),
    );
    let now = Instant::now();
    harness.frame(now);
    harness.frame(now);
    assert_eq!(
        cache.record_count(),
        1,
        "no rest<->motion transition on the first frame"
    );
}

#[test]
/// Changed with Pager on Layer: each page is a layer, a member of the
/// layer around the pager, so a slide moves the pages without the
/// enclosing texture being recorded again.
fn a_nested_pager_slides_without_re_recording_its_ancestor() {
    use iced::widget::text;
    use iced_animate::Motion;
    use std::time::Duration;

    let motion = Motion::new();
    let outer = TextureCache::new();
    let build = |current: usize| -> crate::Element<'_, ()> {
        let pager = crate::pager([text("first"), text("second")])
            .current(current)
            .motion(motion.clone())
            .width(200.0);
        motion.host(Layer::with_cache(outer.clone(), pager)).into()
    };
    let mut harness = Harness::new(Size::new(300.0, 100.0), build(0));
    let start = Instant::now();
    harness.frame(start);
    harness.frame(start);
    assert_eq!(outer.record_count(), 1, "idle");

    let mut harness = harness.rebuild(build(1));
    let mut frame = 0;
    frame += 1;
    harness.frame(start + Duration::from_millis(16 * frame));
    let sliding = outer.record_count();
    for _ in 0..4 {
        frame += 1;
        harness.frame(start + Duration::from_millis(16 * frame));
        assert_eq!(
            outer.record_count(),
            sliding,
            "frame {frame}: the slide records nothing around it"
        );
    }
    // Let the slide arrive and the trailing frames settle.
    for _ in 0..300 {
        frame += 1;
        harness.frame(start + Duration::from_millis(16 * frame));
    }
    let settled = outer.record_count();
    for _ in 0..3 {
        frame += 1;
        harness.frame(start + Duration::from_millis(16 * frame));
    }
    assert_eq!(
        outer.record_count(),
        settled,
        "at rest the outer stops re-recording"
    );
}

#[test]
fn oversized_content_is_drawn_under_its_translate() {
    // 17 000 logical px tall: too large for one texture on the software
    // backend, so it is recorded in tiles. The content is laid out at
    // x = 100 and translated by -100, so it is drawn from x = 0 to 100
    // and nothing to the right.
    let cache = TextureCache::new();
    let tall: crate::Element<'_, ()> = shape()
        .width(100.0)
        .height(17_000.0)
        .fill(Color::from_rgb(1.0, 0.0, 0.0))
        .into();
    let content = row![
        space().width(100.0),
        Layer::with_cache(cache.clone(), tall).translate(Vector::new(-100.0, 0.0))
    ];
    let root = scrollable(content).width(300.0).height(60.0);
    let mut harness = Harness::new(Size::new(300.0, 60.0), root);
    harness.redraw(Instant::now());
    let shot = harness.screenshot(1.0);
    assert_eq!(cache.record_count(), 0, "no one texture was recorded");
    assert_eq!(&shot.pixel(50, 20)[..3], &[255, 0, 0], "translated left");
    assert_eq!(
        &shot.pixel(150, 20)[..3],
        &[255, 255, 255],
        "nothing at the layout position"
    );
}

#[test]
fn oversized_content_stays_inside_the_parent_clip() {
    let cache = TextureCache::new();
    let wide: crate::Element<'_, ()> = shape()
        .width(17_000.0)
        .height(40.0)
        .fill(Color::from_rgb(1.0, 0.0, 0.0))
        .into();
    let content = row![space().width(100.0), Layer::with_cache(cache.clone(), wide)];
    // A 150 px wide clipping parent (a horizontal scrollable lets the
    // content overflow it): the tiles must not paint past it.
    let root = scrollable(content)
        .direction(scrollable::Direction::Horizontal(
            scrollable::Scrollbar::default(),
        ))
        .width(150.0)
        .height(60.0);
    let mut harness = Harness::new(Size::new(300.0, 60.0), root);
    harness.redraw(Instant::now());
    let shot = harness.screenshot(1.0);
    assert_eq!(cache.record_count(), 0, "no one texture was recorded");
    assert_eq!(
        &shot.pixel(120, 20)[..3],
        &[255, 0, 0],
        "inside the parent clip"
    );
    assert_eq!(
        &shot.pixel(200, 20)[..3],
        &[255, 255, 255],
        "outside the parent clip"
    );
}

#[test]
fn oversized_content_is_drawn_at_its_layout_position() {
    // 17 000 logical px exceeds the software backend's 16 384 px texture
    // limit, so the content is recorded in tiles, drawn at its layout
    // position.
    let cache = TextureCache::new();
    let wide: crate::Element<'_, ()> = shape()
        .width(17_000.0)
        .height(40.0)
        .fill(Color::from_rgb(1.0, 0.0, 0.0))
        .into();
    let content = row![space().width(100.0), Layer::with_cache(cache.clone(), wide)];
    let root = scrollable(content)
        .direction(scrollable::Direction::Horizontal(
            scrollable::Scrollbar::default(),
        ))
        .width(300.0)
        .height(60.0);
    let mut harness = Harness::new(Size::new(300.0, 60.0), root);
    harness.redraw(Instant::now());
    let shot = harness.screenshot(1.0);
    assert_eq!(cache.record_count(), 0, "no one texture was recorded");
    assert_eq!(
        &shot.pixel(150, 20)[..3],
        &[255, 0, 0],
        "content starts at x = 100"
    );
    assert_eq!(
        &shot.pixel(50, 20)[..3],
        &[255, 255, 255],
        "nothing left of the layout origin"
    );
}

#[test]
fn oversized_content_collapses_and_takes_clicks_where_it_is_drawn() {
    // Too large for a texture, the content is recorded in tiles and
    // warped as one layer. The software backend draws a genie as its
    // affine stand-in (it has no shader for the neck), and the pointer
    // follows the picture.
    let cache = TextureCache::new();
    let build = |progress: f32| -> crate::Element<'_, Message> {
        let wide = row![
            button("go").on_press(Message::Go),
            shape()
                .width(17_000.0)
                .height(40.0)
                .fill(Color::from_rgb(1.0, 0.0, 0.0))
        ];
        let content = row![
            space().width(100.0),
            Layer::with_cache(cache.clone(), wide).genie(progress, GenieShape::default())
        ];
        scrollable(content)
            .direction(scrollable::Direction::Horizontal(
                scrollable::Scrollbar::default(),
            ))
            .width(300.0)
            .height(60.0)
            .into()
    };

    let now = Instant::now();
    // Fully collapsed: nothing is drawn, and nothing is clickable.
    let mut harness = Harness::new(Size::new(300.0, 60.0), build(0.0));
    harness.frame(now);
    assert_eq!(cache.record_count(), 0, "no one texture was recorded");
    let shot = harness.screenshot(1.0);
    assert_eq!(&shot.pixel(250, 20)[..3], &[255, 255, 255], "gone");
    harness.click("go");
    assert_eq!(harness.into_messages(), vec![]);

    // Half way, scaled about the content's top-left corner at x = 100:
    // the red covers half the height it did, and the button is drawn
    // at half size from that corner, so its old centre is past its
    // picture while the picture's centre is the button's own.
    let mut harness = Harness::new(Size::new(300.0, 60.0), build(0.5));
    harness.frame(now);
    let mut find = iced_test::selector::Selector::find("go");
    harness.operate(&mut find);
    let iced_core::widget::operation::Outcome::Some(Some(target)) = find.finish() else {
        panic!("no button on screen")
    };
    let bounds = target.visible_bounds().expect("the text is visible");
    let shot = harness.screenshot(1.0);
    assert_eq!(&shot.pixel(250, 10)[..3], &[255, 0, 0], "half height");
    assert_eq!(&shot.pixel(250, 45)[..3], &[255, 255, 255], "not full");
    harness.click_at(Point::new(
        bounds.x + bounds.width * 0.9,
        bounds.y + bounds.height * 0.9,
    ));
    assert_eq!(harness.into_messages(), vec![]);

    let mut harness = Harness::new(Size::new(300.0, 60.0), build(0.5));
    harness.frame(now);
    harness.click_at(Point::new(
        100.0 + (bounds.center_x() - 100.0) * 0.5,
        bounds.center_y() * 0.5,
    ));
    assert_eq!(harness.into_messages(), vec![Message::Go]);
}

#[test]
fn a_cached_inside_a_scrollable_renders_without_panicking() {
    use iced::widget::text;
    let cache = TextureCache::new();
    let tall: crate::Element<'_, ()> =
        column((0..40).map(|i| text(format!("row {i}")).into())).into();
    let mut harness = Harness::new(
        Size::new(200.0, 100.0),
        column![
            scrollable(Layer::with_cache(cache, tall)).height(50.0),
            text("below")
        ],
    );
    harness.frame(Instant::now());
}

#[test]
fn live_at_rest_around_unreplayable_content_does_not_redraw_on_idle_frames() {
    use iced_core::renderer as core_renderer;
    use iced_core::widget::tree;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct UnreplayableProbe {
        draws: Arc<AtomicUsize>,
    }

    impl Widget<(), iced::Theme, crate::Renderer> for UnreplayableProbe {
        fn size(&self) -> Size<Length> {
            Size::new(Length::Fixed(40.0), Length::Fixed(40.0))
        }

        fn layout(
            &mut self,
            _tree: &mut Tree,
            _renderer: &crate::Renderer,
            limits: &layout::Limits,
        ) -> layout::Node {
            layout::Node::new(limits.resolve(Length::Fixed(40.0), Length::Fixed(40.0), Size::ZERO))
        }

        fn draw(
            &self,
            _tree: &Tree,
            renderer: &mut crate::Renderer,
            _theme: &iced::Theme,
            _style: &core_renderer::Style,
            layout: Layout<'_>,
            _cursor: mouse::Cursor,
            viewport: &Rectangle,
        ) {
            let _ = self.draws.fetch_add(1, Ordering::Relaxed);
            // Calling `fill_editor` triggers `unkeepable()` on the display list capture,
            // just as `text_editor` and `canvas` do.
            let editor = iced_graphics::text::Editor::default();
            iced_core::text::Renderer::fill_editor(
                renderer,
                &editor,
                layout.position(),
                Color::BLACK,
                *viewport,
            );
        }

        fn tag(&self) -> tree::Tag {
            tree::Tag::stateless()
        }
    }

    let outer_cache = TextureCache::new();
    let inner_cache = TextureCache::new();
    let draws = Arc::new(AtomicUsize::new(0));
    let make = || -> crate::Element<'_, ()> {
        let probe = crate::Element::new(UnreplayableProbe {
            draws: Arc::clone(&draws),
        });
        Layer::with_cache(
            outer_cache.clone(),
            Layer::with_cache(inner_cache.clone(), probe).live_at_rest(true),
        )
        .into()
    };

    let mut harness = Harness::new(Size::new(100.0, 100.0), make());
    let t0 = Instant::now();
    // Frame 1: first draw (discovers unreplayable and records texture once).
    harness.frame(t0);
    // Frame 2: settles at rest, if any.
    harness.frame(t0 + std::time::Duration::from_millis(16));
    let draws_after_settle = draws.load(Ordering::Relaxed);
    let records_after_settle = inner_cache.record_count();

    // Subsequent idle frames: ZERO draws and ZERO texture re-rasterisations!
    for step in 2..6 {
        harness.frame(t0 + std::time::Duration::from_millis(16 * step));
    }
    assert_eq!(
        draws.load(Ordering::Relaxed),
        draws_after_settle,
        "unreplayable content under live_at_rest(true) must not redraw on idle frames"
    );
    assert_eq!(
        inner_cache.record_count(),
        records_after_settle,
        "unreplayable content under live_at_rest(true) must not re-upload textures on idle frames"
    );
}

#[test]
fn feedback_ask_scope_restores_on_unwind() {
    assert!(!FEEDBACK_ASK.with(Cell::get));
    let res = std::panic::catch_unwind(|| {
        let _ = with_feedback_ask_scope(true, || {
            FEEDBACK_ASK.with(|ask| ask.set(true));
            panic!("unwind inside feedback ask scope");
        });
    });
    assert!(res.is_err());
    assert!(
        !FEEDBACK_ASK.with(Cell::get),
        "FEEDBACK_ASK must not leak across sibling trees after unwind"
    );
}

#[test]
fn repeated_identical_overlay_calls_reuse_cached_layout_without_rewalking() {
    let renderer = crate::testing::headless_tiny_skia();
    let cache = TextureCache::new();
    let mut layer = Layer::with_cache(cache, iced::widget::text("hello").size(16))
        .translate(Vector::new(20.0, 10.0));
    let mut tree = Tree::new(&layer as &dyn Widget<(), iced::Theme, crate::Renderer>);
    let limits = layout::Limits::new(Size::ZERO, Size::new(200.0, 100.0));
    let node = layer.layout(&mut tree, &renderer, &limits);
    let viewport = Rectangle::with_size(Size::new(200.0, 100.0));

    let before = native_overlay::OVERLAY_WALKS.with(Cell::get);
    let _ = layer.overlay(
        &mut tree,
        Layout::new(&node),
        &renderer,
        &viewport,
        Vector::ZERO,
    );
    let after_first = native_overlay::OVERLAY_WALKS.with(Cell::get);
    assert_eq!(after_first - before, 1, "first overlay call builds cache");

    for _ in 0..5 {
        let _ = layer.overlay(
            &mut tree,
            Layout::new(&node),
            &renderer,
            &viewport,
            Vector::ZERO,
        );
    }
    assert_eq!(
        native_overlay::OVERLAY_WALKS.with(Cell::get),
        after_first,
        "repeated identical overlay calls must not re-walk or re-clone layout"
    );

    // Changing translation invalidates the projection cache key cleanly.
    let _ = layer.overlay(
        &mut tree,
        Layout::new(&node),
        &renderer,
        &viewport,
        Vector::new(5.0, 0.0),
    );
    assert_eq!(
        native_overlay::OVERLAY_WALKS.with(Cell::get),
        after_first + 1,
        "changed translation must rebuild cached overlay layout"
    );
}

#[test]
fn layer_widget_keeps_a_compact_stack_footprint() {
    let size = std::mem::size_of::<Layer<'_, ()>>();
    assert!(
        size <= 256,
        "Layer stack size regressed to {size} bytes; cold/effect sub-configs must stay boxed"
    );
}

#[test]
fn perspective_setters_mark_composite_tier_and_effects_hash_invalidates_ancestors() {
    use iced_animate::Keyframes;
    use iced_animate::filter::{Filter, FilterList};
    use iced_animate::timeline::{ScrollAxis, ScrollMetrics, ScrollTimeline};
    use iced_animate::transform::TransformOrigin;
    use iced_animate::values::Length as AnimLength;
    use iced_core::{Event, Layout, Shell, clipboard, mouse, window};

    let persp_tl = ScrollTimeline::new(ScrollAxis::Block);
    let origin_tl = ScrollTimeline::new(ScrollAxis::Block);
    let backdrop_tl = ScrollTimeline::new(ScrollAxis::Block);
    persp_tl.update(ScrollMetrics::vertical(0.0, 400.0, 100.0));
    origin_tl.update(ScrollMetrics::vertical(0.0, 400.0, 100.0));
    backdrop_tl.update(ScrollMetrics::vertical(0.0, 400.0, 100.0));

    let perspective = Anim::from_timeline(&persp_tl, Keyframes::between(400.0_f32, 1200.0));
    let origin = Anim::from_timeline(
        &origin_tl,
        Keyframes::between(TransformOrigin::TOP_LEFT, TransformOrigin::CENTER),
    );
    let backdrop_filter = Anim::from_timeline(
        &backdrop_tl,
        Keyframes::between(
            FilterList::new([Filter::Blur(AnimLength::px(2.0))]),
            FilterList::new([Filter::Blur(AnimLength::px(10.0))]),
        ),
    );

    let mut member: Layer<'_, ()> = layer(square::<()>(Color::BLACK))
        .perspective(perspective.clone())
        .perspective_origin(origin.clone())
        .backdrop_filter(backdrop_filter);

    assert_eq!(perspective.tier(), Some(Tier::Composite));
    assert_eq!(origin.tier(), Some(Tier::Composite));

    let renderer = crate::testing::headless_tiny_skia();
    let viewport = Rectangle::with_size(Size::new(100.0, 100.0));
    let mut tree = Tree::new(&member as &dyn Widget<(), iced_core::Theme, crate::Renderer>);
    let node = Widget::layout(
        &mut member,
        &mut tree,
        &renderer,
        &layout::Limits::new(Size::ZERO, viewport.size()),
    );

    let outer_cache = TextureCache::new();
    let outer_surface = TextureCache::new();
    let outer_node = Rc::new(scene_node::Node::new(outer_cache.clone()));

    let redraw = |member: &mut Layer<'_, ()>, tree: &mut Tree| {
        let _ = outer_surface.take_invalidated();
        let event = Event::Window(window::Event::RedrawRequested(Instant::now()));
        let mut messages: Vec<()> = Vec::new();
        let mut shell = Shell::new(&mut messages);
        let mut null = clipboard::Null;
        crate::ancestors::with_layer(&outer_cache, &outer_surface, &outer_node, || {
            Widget::update(
                member,
                tree,
                &event,
                Layout::new(&node),
                mouse::Cursor::Unavailable,
                &renderer,
                &mut null,
                &mut shell,
                &viewport,
            );
        });
        outer_surface.take_invalidated()
    };

    // First frame seeds `last_effects_hash` without ancestor invalidation.
    let _ = redraw(&mut member, &mut tree);
    // Stationary frame triggers no ancestor invalidation.
    assert!(!redraw(&mut member, &mut tree));

    // Changing backdrop_filter via timeline invalidates the enclosing ancestor surface.
    assert!(backdrop_tl.update(ScrollMetrics::vertical(150.0, 400.0, 100.0)));
    assert!(
        redraw(&mut member, &mut tree),
        "backdrop_filter change must invalidate enclosing ancestor"
    );
    assert!(!redraw(&mut member, &mut tree));

    // Changing perspective via timeline invalidates the enclosing ancestor surface.
    assert!(persp_tl.update(ScrollMetrics::vertical(150.0, 400.0, 100.0)));
    assert!(
        redraw(&mut member, &mut tree),
        "perspective change must invalidate enclosing ancestor"
    );
    assert!(!redraw(&mut member, &mut tree));
}

#[test]
fn composed_transform_pose_and_opacity_mark_composite_tier() {
    use std::time::Duration;

    use crate::{
        AnimLayer, AnimationOptions, Compose, CompositeOperation, Discrete,
        IterationCompositeOperation, ScrollAxis, ScrollMetrics, ScrollTimeline, TimelineOptions,
        TransformPose, frosted,
    };
    use iced_animate::transform::TransformList;
    use iced_animate::{Curve, Keyframes, Motion, TimingFunction, key};
    use iced_core::Degrees;

    fn assert_compose<T: Compose>() {}
    assert_compose::<f32>();
    assert_compose::<TransformList>();
    assert_compose::<Discrete<u8>>();

    let motion = Motion::new();
    let curve = Curve::ease(TimingFunction::Linear, Duration::from_millis(200));
    let tl = ScrollTimeline::new(ScrollAxis::Block);
    let _ = tl.update(ScrollMetrics::vertical(0.0, 400.0, 100.0));

    let composed_pose = TransformPose::compose(
        TransformList::new(),
        [
            AnimLayer::timeline(
                &tl,
                Keyframes::between(
                    TransformList::new(),
                    TransformList::new().translate(0.0, -40.0),
                ),
                TimelineOptions::default().with_composite(CompositeOperation::Add),
            ),
            AnimLayer::clock(
                &motion,
                key!(),
                &curve,
                Keyframes::between(
                    TransformList::new().scale(1.0, 1.0),
                    TransformList::new().scale(1.1, 1.1),
                ),
                AnimationOptions::new()
                    .with_composite(CompositeOperation::Accumulate)
                    .with_iteration_composite(IterationCompositeOperation::Replace),
            ),
            AnimLayer::anim(
                Anim::constant(TransformList::new().rotate(Degrees(5.0))),
                CompositeOperation::Add,
            ),
        ],
    );
    let animated_pose = TransformPose::animate(
        &motion,
        key!(),
        &curve,
        Keyframes::between(
            TransformList::new(),
            TransformList::new().rotate(Degrees(15.0)),
        ),
        TransformList::new(),
        AnimationOptions::new().with_composite(CompositeOperation::Add),
    );
    let composed_opacity = Anim::compose(
        0.5_f32,
        [AnimLayer::timeline(
            &tl,
            Keyframes::between(0.0_f32, 0.5),
            TimelineOptions::default().with_composite(CompositeOperation::Add),
        )],
    );

    let _member: Layer<'_, ()> = layer(square::<()>(Color::BLACK))
        .transform(composed_pose.clone())
        .opacity(composed_opacity.clone());
    let _animated_layer: Layer<'_, ()> =
        layer(square::<()>(Color::BLACK)).transform(animated_pose.clone());
    let _frosted: crate::Frosted<()> =
        frosted(TextureCache::new()).opacity(composed_opacity.clone());

    assert_eq!(composed_pose.tier(), Some(Tier::Composite));
    assert_eq!(animated_pose.tier(), Some(Tier::Composite));
    assert_eq!(composed_opacity.tier(), Some(Tier::Composite));
    assert!(composed_opacity.driven_version().is_some());
}

#[test]
fn composed_effects_mark_composite_tier() {
    use crate::{
        AnimLayer, ClipPath, CompositeOperation, Inset, ScrollAxis, ScrollMetrics, ScrollTimeline,
        TimelineOptions,
    };
    use iced_animate::Keyframes;
    use iced_animate::filter::{Filter, FilterList};
    use iced_animate::shadow::{BoxShadow, BoxShadowList};
    use iced_animate::values::Length as AnimLength;

    let tl = ScrollTimeline::new(ScrollAxis::Block);
    let _ = tl.update(ScrollMetrics::vertical(0.0, 400.0, 100.0));

    let composed_filter = Anim::compose(
        FilterList::none(),
        [AnimLayer::timeline(
            &tl,
            Keyframes::between(
                FilterList::new([Filter::Blur(AnimLength::px(1.0))]),
                FilterList::new([Filter::Blur(AnimLength::px(4.0))]),
            ),
            TimelineOptions::default().with_composite(CompositeOperation::Add),
        )],
    );
    let composed_shadow = Anim::compose(
        BoxShadowList::none(),
        [AnimLayer::timeline(
            &tl,
            Keyframes::between(
                BoxShadowList::from(
                    BoxShadow::new(Vector::new(0.0, 2.0), Color::BLACK).with_blur_radius(4.0),
                ),
                BoxShadowList::from(
                    BoxShadow::new(Vector::new(0.0, 6.0), Color::BLACK).with_blur_radius(12.0),
                ),
            ),
            TimelineOptions::default().with_composite(CompositeOperation::Add),
        )],
    );
    let composed_clip = Anim::compose(
        ClipPath::none(),
        [AnimLayer::timeline(
            &tl,
            Keyframes::between(
                ClipPath::inset(Inset::uniform(AnimLength::px(2.0))),
                ClipPath::inset(Inset::uniform(AnimLength::px(8.0))),
            ),
            TimelineOptions::default().with_composite(CompositeOperation::Replace),
        )],
    );

    let _member: Layer<'_, ()> = layer(square::<()>(Color::BLACK))
        .filter(composed_filter.clone())
        .box_shadow(composed_shadow.clone())
        .clip_path(composed_clip.clone());

    assert_eq!(composed_filter.tier(), Some(Tier::Composite));
    assert_eq!(composed_shadow.tier(), Some(Tier::Composite));
    assert_eq!(composed_clip.tier(), Some(Tier::Composite));
}

#[test]
fn composed_timeline_layers_invalidate_enclosing_ancestor() {
    use crate::{
        AnimLayer, CompositeOperation, ScrollAxis, ScrollMetrics, ScrollTimeline, TimelineOptions,
        TransformPose,
    };
    use iced_animate::Keyframes;
    use iced_animate::transform::TransformList;
    use iced_core::{Event, Layout, Shell, clipboard, mouse, window};

    let parallax_tl = ScrollTimeline::new(ScrollAxis::Block);
    let opacity_tl = ScrollTimeline::new(ScrollAxis::Block);
    let _ = parallax_tl.update(ScrollMetrics::vertical(0.0, 400.0, 100.0));
    let _ = opacity_tl.update(ScrollMetrics::vertical(0.0, 400.0, 100.0));

    let composed_pose = TransformPose::compose(
        TransformList::new(),
        [AnimLayer::timeline(
            &parallax_tl,
            Keyframes::between(
                TransformList::new(),
                TransformList::new().translate(0.0, -40.0),
            ),
            TimelineOptions::default().with_composite(CompositeOperation::Add),
        )],
    );
    let composed_opacity = Anim::compose(
        0.5_f32,
        [AnimLayer::timeline(
            &opacity_tl,
            Keyframes::between(0.0_f32, 0.5),
            TimelineOptions::default().with_composite(CompositeOperation::Add),
        )],
    );

    let mut member: Layer<'_, ()> = layer(square::<()>(Color::BLACK))
        .transform(composed_pose)
        .opacity(composed_opacity.clone());

    let renderer = crate::testing::headless_tiny_skia();
    let viewport = Rectangle::with_size(Size::new(100.0, 100.0));
    let mut tree = Tree::new(&member as &dyn Widget<(), iced_core::Theme, crate::Renderer>);
    let node = Widget::layout(
        &mut member,
        &mut tree,
        &renderer,
        &layout::Limits::new(Size::ZERO, viewport.size()),
    );

    let outer_cache = TextureCache::new();
    let outer_surface = TextureCache::new();
    let outer_node = Rc::new(scene_node::Node::new(outer_cache.clone()));
    let redraw = |member: &mut Layer<'_, ()>, tree: &mut Tree| {
        let _ = outer_surface.take_invalidated();
        let event = Event::Window(window::Event::RedrawRequested(Instant::now()));
        let mut messages: Vec<()> = Vec::new();
        let mut shell = Shell::new(&mut messages);
        let mut null = clipboard::Null;
        crate::ancestors::with_layer(&outer_cache, &outer_surface, &outer_node, || {
            Widget::update(
                member,
                tree,
                &event,
                Layout::new(&node),
                mouse::Cursor::Unavailable,
                &renderer,
                &mut null,
                &mut shell,
                &viewport,
            );
        });
        outer_surface.take_invalidated()
    };

    let _ = redraw(&mut member, &mut tree);
    assert!(!redraw(&mut member, &mut tree));

    assert!(parallax_tl.update(ScrollMetrics::vertical(150.0, 400.0, 100.0)));
    assert!(
        redraw(&mut member, &mut tree),
        "composed TransformPose timeline update must invalidate enclosing ancestor"
    );
    assert!(!redraw(&mut member, &mut tree));

    let before_ver = composed_opacity.driven_version();
    assert!(opacity_tl.update(ScrollMetrics::vertical(150.0, 400.0, 100.0)));
    assert_ne!(composed_opacity.driven_version(), before_ver);
    assert!(
        redraw(&mut member, &mut tree),
        "composed opacity timeline update must invalidate enclosing ancestor"
    );
}
