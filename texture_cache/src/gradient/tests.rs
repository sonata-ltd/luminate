#![allow(clippy::many_single_char_names)]

use super::*;
#[cfg(feature = "tiny-skia")]
use iced_animate::gradient::{CircleSize, LineOffset, Position, RadialShape};
use iced_animate::gradient::{Gradient, Side};
use iced_core::{Color, Point};

#[cfg(feature = "tiny-skia")]
fn red_to_clear() -> Gradient {
    Gradient::radial(RadialShape::circle(CircleSize::Extent(
        iced_animate::gradient::Extent::ClosestSide,
    )))
    .stop(Color::from_rgb(1.0, 0.0, 0.0))
    .stop(Color::TRANSPARENT)
}

fn solid(color: Color) -> Gradient {
    Gradient::linear(Side::Right).stop(color)
}

/// Pixel `(x, y)` alone, as the software backend stores it (sRGB).
fn shade(device: &Device, terms: &[(f32, PaintTerm)], x: i32, y: i32) -> [u8; 4] {
    device.shade_rect(terms, [x, y, x + 1, y + 1], Encoding::Srgb)[0]
}

#[test]
fn invalid_and_empty_paint_is_not_drawable() {
    let resolved = Arc::new(solid(Color::BLACK).resolve(Size::new(10.0, 10.0)).unwrap());
    let bounds = Rectangle::with_size(Size::new(10.0, 10.0));
    let paint = GradientPaint::new(Arc::clone(&resolved), bounds);
    assert!(paint.drawable());
    assert!(!paint.clone().with_opacity(0.0).drawable());
    assert!(!paint.clone().with_opacity(f32::NAN).drawable());
    assert!(!GradientPaint::new(resolved, Rectangle::with_size(Size::ZERO)).drawable());
    assert!(paint.device(1.0, [0.0, 0.0]).is_some());
    assert!(paint.device(f32::NAN, [0.0, 0.0]).is_none());
}

#[test]
fn a_snapshot_keeps_its_first_usable_box_across_resizes() {
    let mix = GradientMix::frozen([(1.0, solid(Color::BLACK))]);
    let layer = |size| gradient(mix.clone()).gradient_box(Rectangle::with_size(size));
    let state = State::default();
    let bounds = Rectangle::with_size(Size::new(4.0, 4.0));
    let paint = |size, area| {
        layer(size)
            .paint(area, &bounds)
            .and_then(|inputs| inputs.resolve(&state))
    };
    assert!(paint(Size::new(0.0, 4.0), bounds).is_none());
    assert!(paint(Size::new(2.0, 2.0), Rectangle::with_size(Size::ZERO)).is_none());
    let first = paint(bounds.size(), bounds).unwrap();
    let PaintTerm::Snapshot(raster) = &first.terms()[0].1 else {
        panic!("expected a snapshot");
    };
    let grid = raster.grid(1.0, Encoding::Srgb);
    assert_eq!((grid.width, grid.height), (4, 4));
    assert!(paint(Size::ZERO, bounds).is_none());
    let resized = paint(Size::new(3.0, 2.0), bounds).unwrap();
    let PaintTerm::Snapshot(reused) = &resized.terms()[0].1 else {
        panic!("expected a snapshot");
    };
    assert!(Arc::ptr_eq(raster, reused));
}

#[test]
fn a_raster_is_the_same_bytes_whole_or_pixel_by_pixel() {
    let size = Size::new(270.0, 270.0);
    for (side, dither, storage) in [
        (Side::Right, true, dither::Storage::AsComputed),
        (Side::Left, false, dither::Storage::Srgb),
        (Side::Bottom, true, dither::Storage::Srgb),
        (Side::Top, false, dither::Storage::AsComputed),
    ] {
        let resolved = Gradient::linear(side)
            .stop(Color::WHITE)
            .stop(Color::BLACK)
            .resolve(size)
            .unwrap();
        let paint = GradientPaint::new(
            Arc::new(resolved),
            Rectangle::new(Point::new(-9.25, -17.5), size),
        )
        .with_corners(4.25)
        .with_dither(dither)
        .with_opacity(0.73);
        let mut device = paint.device(1.0, [0.0; 2]).unwrap();
        device.storage = storage;
        let rect = [-9, 230, 261, 253];
        let expected: Vec<_> = (rect[1]..rect[3])
            .flat_map(|y| (rect[0]..rect[2]).map(move |x| (x, y)))
            .map(|(x, y)| shade(&device, paint.terms(), x, y))
            .collect();
        // Exact: each pixel is measured from its own cell, whatever is asked.
        assert_eq!(
            device.shade_rect(paint.terms(), rect, Encoding::Srgb),
            expected
        );
    }
}

/// The dither's anchor is the phase of the
/// gradient box's rounded device origin in the noise's 64-pixel period,
/// exact for every finite origin (an `f32` that large is a whole number),
/// never a saturated `i32`.
#[test]
fn the_dither_anchor_is_the_box_origins_phase() {
    let size = Size::new(1e9, 1e9);
    let resolved = Arc::new(solid(Color::BLACK).resolve(size).unwrap());
    for (origin, phase) in [
        (0.0_f32, 0),
        (5.0, 5),
        (-1.0, 63),
        (70.4, 6),
        (-8_388_609.0, 63),
        (-3e9, 0),
        (3e9, 0),
    ] {
        let rect = Rectangle::new(Point::new(origin, -origin), size);
        let device = GradientPaint::new(Arc::clone(&resolved), rect)
            .device(1.0, [0.0, 0.0])
            .unwrap();
        let other = (64 - phase) % 64;
        assert_eq!(device.anchor, [phase, other], "origin {origin}");
    }
    // Shifting any origin — including a half-pixel origin crossing zero — by an
    // integer grid offset must advance the phase by the exact same integer mod 64.
    for origin in [-70.5_f64, -0.5, 0.5, 19.5] {
        for shift in [-90_i32, -1, 1, 64, 90] {
            let shifted = super::dither_phase(origin + f64::from(shift));
            let expected = (super::dither_phase(origin) + shift).rem_euclid(64);
            assert_eq!(
                shifted, expected,
                "dither_phase({origin} + {shift}) must match phase + {shift} (mod 64)"
            );
        }
    }
    // 1-ULP boundary values around ±0.5, signed zero, sub-half negatives,
    // non-finite values, and huge exact integers.
    for (origin, expected) in [
        (0.5_f64.next_down(), 0),
        (0.5_f64, 1),
        ((-0.5_f64).next_down(), 63),
        (-0.5_f64, 0),
        ((-0.5_f64).next_up(), 0),
        (-0.0_f64, 0),
        (0.0_f64, 0),
        (-1e-30_f64, 0),
        ((-1.0_f64).next_up(), 63),
        ((-1.0_f64).next_down(), 63),
        (f64::NAN, 0),
        (f64::INFINITY, 0),
        (f64::NEG_INFINITY, 0),
        (2_f64.powi(53), 0),
        (-2_f64.powi(53), 0),
        (2_f64.powi(53) + 64.0, 0),
        (f64::MAX, 0),
        (f64::MIN, 0),
    ] {
        assert_eq!(
            super::dither_phase(origin),
            expected,
            "dither_phase({origin:?})"
        );
    }
    #[cfg(feature = "wgpu")]
    {
        for origin in [-70.5_f64, -0.5, 0.5, 27.5, 92.5] {
            for grid in [i32::MIN, -90, -50, -1, 0, 1, 10, 64, 90, i32::MAX] {
                let target_anchor = super::dither_phase_in_grid(origin, grid);
                assert!((0..64).contains(&target_anchor));
                let world_anchor = super::dither_phase(origin);
                // Any target pixel `tx` corresponds to world pixel `tx + grid`.
                for tx in [0_i32, 1, 17, 63] {
                    let target_u = super::pixel_phase(tx, target_anchor);
                    let world_u = super::pixel_phase(
                        (tx.rem_euclid(64) + grid.rem_euclid(64)).rem_euclid(64),
                        world_anchor,
                    );
                    assert_eq!(target_u, world_u, "origin={origin} grid={grid} tx={tx}");
                }
            }
        }
    }
}

/// The device placement covers whole pixels outwards, and fractional
/// edges are covered exactly (asserted exactly: coverage × 255, rounded).
#[test]
fn fractional_edges_are_covered_exactly() {
    let resolved = Arc::new(solid(Color::BLACK).resolve(Size::new(10.0, 10.0)).unwrap());
    let paint = GradientPaint::new(
        resolved.clone(),
        Rectangle::new(Point::new(0.25, 0.0), Size::new(10.0, 10.0)),
    )
    .with_dither(false);
    let device = paint.device(1.0, [0.0, 0.0]).unwrap();
    assert_eq!(device.pixels, [0, 0, 11, 10]);
    assert_eq!(shade(&device, paint.terms(), 0, 5), [0, 0, 0, 191]);
    assert_eq!(shade(&device, paint.terms(), 5, 5), [0, 0, 0, 255]);
    assert_eq!(shade(&device, paint.terms(), 10, 5), [0, 0, 0, 64]);
}

/// One resolution draws in either encoding (the bake follows the
/// renderer): opaque mid-grey stores 128 as sRGB-encoded bytes either way
/// (exact: the linear-light path re-encodes the decoded value).
#[test]
fn one_paint_draws_in_either_encoding() {
    let size = Size::new(10.0, 10.0);
    let paint = GradientPaint::new(
        solid(Color::from_rgb8(128, 128, 128)),
        Rectangle::with_size(size),
    )
    .with_dither(false);
    let mut device = paint.device(1.0, [0.0, 0.0]).unwrap();
    device.storage = dither::Storage::AsComputed;
    let srgb = device.shade_rect(paint.terms(), [5, 5, 6, 6], Encoding::Srgb);
    device.storage = dither::Storage::Srgb;
    let linear = device.shade_rect(paint.terms(), [5, 5, 6, 6], Encoding::Linear);
    assert_eq!(srgb, [[128, 128, 128, 255]]);
    assert_eq!(linear, srgb);
}

#[cfg(feature = "tiny-skia")]
mod software_tests {
    use super::*;
    use crate::{Layer, TextureCache, stack, test_support::Harness};
    use iced::widget::text;
    use iced::widget::{button, container};
    use iced_core::time::Instant;

    /// A fill at the bottom of a bottom-anchored scrollable, 1 400 px down
    /// its content, in a layer: `state` 0 black, 1 red, 2 removed.
    fn scrolled(cache: &TextureCache, state: u8, auto: bool) -> crate::Element<'static, ()> {
        let fill: crate::Element<'static, ()> = match state {
            0 | 1 => gradient(solid(if state == 0 {
                Color::BLACK
            } else {
                Color::from_rgb(1.0, 0.0, 0.0)
            }))
            .width(20)
            .height(20)
            .into(),
            _ => iced::widget::space().width(20).height(20).into(),
        };
        let column = iced::widget::column![iced::widget::space().width(20).height(1400), fill];
        let content: crate::Element<'static, ()> = iced::widget::scrollable(column)
            .anchor_bottom()
            .width(50)
            .height(40)
            .into();
        Layer::with_cache(cache.clone(), container(content).padding(10))
            .auto_invalidate(auto)
            .into()
    }

    /// What a fill tells its layer — when it changes and
    /// when it is removed — is where it was painted in the layer's own
    /// space, the scroll between them included: (10, 30) here, not its
    /// unscrolled layout position (10, 1 410).
    #[test]
    fn a_scrolled_fill_tells_its_layer_where_it_was_painted() {
        let painted = Rectangle::new(Point::new(10.0, 30.0), Size::new(20.0, 20.0));
        let covers = |damage: Option<Vec<Rectangle>>| {
            damage.is_none_or(|regions| {
                regions
                    .iter()
                    .any(|r| r.intersection(&painted) == Some(painted))
            })
        };
        for auto in [false, true] {
            let cache = TextureCache::new();
            let mut harness = Harness::new(Size::new(60.0, 60.0), scrolled(&cache, 0, auto));
            harness.frame(Instant::now());
            harness.frame(Instant::now());
            // Changed.
            let mut harness = harness.rebuild(scrolled(&cache, 1, auto));
            harness.redraw(Instant::now());
            assert!(cache.is_invalidated(), "the change is told");
            let damage = cache.damage_regions();
            assert!(covers(damage.clone()), "auto {auto}: changed: {damage:?}");
            harness.draw();
            harness.frame(Instant::now());
            // Removed.
            let mut harness = harness.rebuild(scrolled(&cache, 2, auto));
            harness.redraw(Instant::now());
            assert!(cache.is_invalidated(), "the removal is told");
            let damage = cache.damage_regions();
            assert!(covers(damage.clone()), "auto {auto}: removed: {damage:?}");
        }
    }

    /// The same class through a member layer turned and moved: the fill is
    /// baked into the member's texture, and tells the member's own space.
    #[test]
    fn a_fill_in_a_turned_member_tells_the_members_space() {
        use iced_animate::transform::TransformList;
        let outer = TextureCache::new();
        let inner = TextureCache::new();
        let build = |state: u8| -> crate::Element<'static, ()> {
            let fill: crate::Element<'static, ()> = if state < 2 {
                gradient(solid(if state == 0 {
                    Color::BLACK
                } else {
                    Color::WHITE
                }))
                .width(20)
                .height(20)
                .into()
            } else {
                iced::widget::space().width(20).height(20).into()
            };
            let member = Layer::with_cache(inner.clone(), container(fill).padding(3))
                .auto_invalidate(false)
                .transform(TransformList::new().rotate(iced_core::Degrees(15.0)))
                .translate(iced_core::Vector::new(30.0, 5.0));
            Layer::with_cache(outer.clone(), container(member).padding(10))
                .auto_invalidate(false)
                .into()
        };
        // The fill sits at (13, 13) in the member's own layout space.
        let painted = Rectangle::new(Point::new(13.0, 13.0), Size::new(20.0, 20.0));
        let covers = |damage: Option<Vec<Rectangle>>| {
            damage.is_none_or(|regions| {
                regions
                    .iter()
                    .any(|r| r.intersection(&painted) == Some(painted))
            })
        };
        let mut harness = Harness::new(Size::new(80.0, 80.0), build(0));
        harness.frame(Instant::now());
        harness.frame(Instant::now());
        let mut harness = harness.rebuild(build(1));
        harness.redraw(Instant::now());
        let damage = inner.damage_regions();
        assert!(
            inner.is_invalidated() && covers(damage.clone()),
            "changed: {damage:?}"
        );
        harness.draw();
        harness.frame(Instant::now());
        let mut harness = harness.rebuild(build(2));
        harness.redraw(Instant::now());
        let damage = inner.damage_regions();
        assert!(
            inner.is_invalidated() && covers(damage.clone()),
            "removed: {damage:?}"
        );
    }

    #[test]
    fn a_frozen_gradient_draws_after_an_empty_first_layout() {
        let mix = GradientMix::frozen([(1.0, solid(Color::from_rgb(1.0, 0.0, 0.0)))]);
        let size = Size::new(4.0, 4.0);
        let layer = |width, height| gradient(mix.clone()).width(width).height(height);
        let mut fresh: Harness<'_, ()> = Harness::new(size, layer(4.0, 4.0));
        fresh.frame(Instant::now());
        let red = fresh.screenshot(1.0).pixel(2, 2);
        assert!(matches!(red, [254..=255, 0, 0, 255]));
        for (width, height) in [(0.0, 4.0), (4.0, 0.0)] {
            let mut harness: Harness<'_, ()> = Harness::new(size, layer(width, height));
            harness.frame(Instant::now());
            assert_eq!(harness.screenshot(1.0).pixel(2, 2), [255; 4]);
            harness = harness.rebuild(layer(4.0, 4.0));
            for _ in 0..3 {
                harness.frame(Instant::now());
                assert_eq!(harness.screenshot(1.0).pixel(2, 2), red);
            }
        }
    }

    #[test]
    fn a_radial_fill_has_a_bright_centre_and_rounded_corners() {
        let element: crate::Element<'_, ()> = gradient(red_to_clear()).width(80).height(40).into();
        let mut harness = Harness::new(Size::new(80.0, 40.0), element);
        harness.frame(Instant::now());
        let shot = harness.screenshot(1.0);
        assert!(shot.pixel(40, 20)[1] < 20, "{:?}", shot.pixel(40, 20));
        assert!(shot.pixel(0, 0)[1] > 245);
        let mut round: Harness<'_, ()> = Harness::new(
            Size::new(40.0, 40.0),
            gradient(solid(Color::BLACK)).border_radius(20.0),
        );
        round.frame(Instant::now());
        assert_eq!(round.screenshot(2.0).pixel(0, 0), [255; 4]);
        assert_eq!(round.screenshot(2.0).pixel(40, 40), [0, 0, 0, 255]);
    }

    #[test]
    fn a_gradient_inside_a_cache_updates_after_view_rebuild() {
        let cache = TextureCache::new();
        let element = |color| -> crate::Element<'_, ()> {
            Layer::with_cache(cache.clone(), gradient(solid(color)).width(40).height(40)).into()
        };
        let mut harness = Harness::new(Size::new(40.0, 40.0), element(Color::BLACK));
        harness.frame(Instant::now());
        assert_eq!(harness.screenshot(1.0).pixel(20, 20), [0, 0, 0, 255]);
        let mut harness = harness.rebuild(element(Color::WHITE));
        harness.frame(Instant::now());
        assert_eq!(harness.screenshot(1.0).pixel(20, 20), [255; 4]);
    }

    #[test]
    fn an_overlay_does_not_capture_clicks_from_content() {
        let element: crate::Element<'_, bool> = stack![
            button(text("Play")).on_press(true),
            gradient(red_to_clear())
        ]
        .into();
        let mut harness = Harness::new(Size::new(80.0, 40.0), container(element));
        harness.click("Play");
        assert_eq!(harness.into_messages(), vec![true]);
    }

    #[test]
    fn animated_opacity_invalidates_cached_ancestors_and_then_stops() {
        use iced_animate::{Curve, Motion, MotionKey, SpringParams};
        use std::time::Duration;
        let motion = Motion::new();
        let key = MotionKey::unique();
        let cache = TextureCache::new();
        let curve = Curve::spring(SpringParams::new(0.0, Duration::from_millis(200)));
        let build = |target| -> crate::Element<'_, ()> {
            let opacity = motion.to(key, &curve, target);
            motion
                .host(Layer::with_cache(
                    cache.clone(),
                    gradient(solid(Color::BLACK))
                        .opacity(opacity)
                        .width(40)
                        .height(40),
                ))
                .into()
        };
        let mut harness = Harness::new(Size::new(40.0, 40.0), build(0.0_f32));
        let start = Instant::now();
        harness.frame(start);
        harness.frame(start);
        let before = cache.record_count();
        let mut harness = harness.rebuild(build(1.0));
        for frame in 1..=10 {
            harness.frame(start + Duration::from_millis(frame * 16));
        }
        assert!(
            cache.record_count() > before + 1,
            "cached pixels follow the animation"
        );
        for frame in 11..=250 {
            harness.frame(start + Duration::from_millis(frame * 16));
        }
        assert_eq!(
            harness.screenshot(1.0).pixel(20, 20),
            [0, 0, 0, 255],
            "final pose recorded"
        );
        let settled = cache.record_count();
        for frame in 251..=255 {
            harness.frame(start + Duration::from_millis(frame * 16));
        }
        assert_eq!(
            cache.record_count(),
            settled,
            "idle paint does not keep recording"
        );
    }

    /// A change tells the enclosing layer only the fill's own area, not
    /// "everything".
    #[test]
    fn a_change_damages_only_the_fills_region() {
        let cache = TextureCache::new();
        let element = |color| -> crate::Element<'_, ()> {
            Layer::with_cache(
                cache.clone(),
                container(gradient(solid(color)).width(20).height(20)).padding(30),
            )
            .into()
        };
        let mut harness = Harness::new(Size::new(80.0, 80.0), element(Color::BLACK));
        harness.frame(Instant::now());
        crate::testing::log_received_regions(true);
        let mut harness = harness.rebuild(element(Color::WHITE));
        harness.redraw(Instant::now());
        let received = crate::testing::take_received_regions();
        crate::testing::log_received_regions(false);
        let (_, regions, _) = received
            .iter()
            .find(|(id, _, _)| *id == cache.id())
            .expect("the layer was told");
        let regions = regions.as_ref().expect("a region, not everything");
        assert_eq!(
            regions,
            &vec![Rectangle::new(
                Point::new(30.0, 30.0),
                Size::new(20.0, 20.0)
            )]
        );
    }

    /// Asymmetric corners, normalised as CSS does (40 px on a 40 px side).
    #[test]
    fn asymmetric_corners_can_extend_beyond_the_midpoint() {
        let corners = border::Radius {
            top_left: 40.0,
            ..Default::default()
        };
        let mut harness: Harness<'_, ()> = Harness::new(
            Size::new(40.0, 40.0),
            gradient(solid(Color::BLACK)).border_radius(corners),
        );
        harness.frame(Instant::now());
        let shot = harness.screenshot(1.0);
        assert_eq!(shot.pixel(0, 25), [255; 4]);
        assert_eq!(shot.pixel(30, 30), [0, 0, 0, 255]);
    }

    /// Moving by whole pixels and redrawing reuse the raster; a new scale
    /// does not.
    #[test]
    fn the_software_raster_is_reused_until_the_paint_changes() {
        let resolved = Arc::new(red_to_clear().resolve(Size::new(20.0, 30.0)).unwrap());
        let paint = GradientPaint::new(resolved, Rectangle::with_size(Size::new(20.0, 30.0)));
        let cache = GradientCache::default();
        let device = paint.device(1.0, [0.0, 0.0]).unwrap();
        let first = cache.strips(&paint, device, device.pixels);
        let again = cache.strips(&paint, device, device.pixels);
        assert_eq!(first[0].0.id(), again[0].0.id());
        let dense = paint.device(2.0, [0.0, 0.0]).unwrap();
        let other = cache.strips(&paint, dense, dense.pixels);
        assert_ne!(first[0].0.id(), other[0].0.id());
    }

    /// A fill larger than any one image is drawn in strips: it never
    /// vanishes.
    #[test]
    fn a_huge_fill_is_drawn_in_strips() {
        let size = Size::new(4096.0, 2048.0);
        let resolved = Arc::new(solid(Color::BLACK).resolve(size).unwrap());
        let paint = GradientPaint::new(resolved, Rectangle::with_size(size));
        let device = paint.device(1.0, [0.0, 0.0]).unwrap();
        let strips = GradientCache::default().strips(&paint, device, device.pixels);
        assert!(strips.len() >= 2);
        let rows: i32 = strips.iter().map(|(_, r)| r[3] - r[1]).sum();
        assert_eq!(rows, 2048);
    }

    /// A hard stop at 10.25 px: the pixel over it is box-filtered, three
    /// quarters white.
    #[test]
    fn a_hard_stop_is_filtered_on_the_software_backend() {
        let g = Gradient::linear(Side::Right)
            .stop_at(Color::BLACK, LineOffset::px(10.25))
            .stop_at(Color::WHITE, LineOffset::px(10.25));
        let mut harness: Harness<'_, ()> =
            Harness::new(Size::new(20.0, 4.0), gradient(g).dither(false));
        harness.frame(Instant::now());
        let shot = harness.screenshot(1.0);
        assert_eq!(shot.pixel(9, 2), [0, 0, 0, 255]);
        assert_eq!(shot.pixel(10, 2), [191, 191, 191, 255]);
        assert_eq!(shot.pixel(11, 2), [255; 4]);
    }

    #[test]
    fn the_gradient_box_limits_the_painted_area() {
        let element: crate::Element<'_, ()> = gradient(solid(Color::BLACK))
            .gradient_box(Rectangle::new(
                Point::new(10.0, 10.0),
                Size::new(10.0, 10.0),
            ))
            .width(40)
            .height(40)
            .into();
        let mut harness = Harness::new(Size::new(40.0, 40.0), element);
        harness.frame(Instant::now());
        let shot = harness.screenshot(1.0);
        assert_eq!(shot.pixel(5, 5), [255; 4]);
        assert_eq!(shot.pixel(15, 15), [0, 0, 0, 255]);
        let _ = Position::center();
    }

    /// Pixel `p`'s colour before quantisation, as `device_bytes` draws it.
    fn unquantised(g: &Gradient, size: Size, p: [i32; 2]) -> [f32; 4] {
        let paint = GradientPaint::new(g.clone(), Rectangle::with_size(size));
        let device = paint.device(1.0, [0.0, 0.0]).unwrap();
        let draw = device.draw(paint.terms(), Encoding::Srgb, [0.0, 0.0]);
        let p_rel = [p[0] as f32 + 0.5, p[1] as f32 + 0.5];
        draw.store
            .shade(&draw.params, p_rel, &mut |_| [0.0; 4])
            .map_or([0.0; 4], |(color, _)| color)
    }

    fn device_bytes(
        g: &Gradient,
        size: Size,
        dither: bool,
        offset: [f32; 2],
    ) -> (Vec<[u8; 4]>, [i32; 4]) {
        let resolved = Arc::new(g.resolve(size).unwrap());
        let paint = GradientPaint::new(Arc::clone(&resolved), Rectangle::with_size(size))
            .with_dither(dither);
        let device = paint.device(1.0, offset).unwrap();
        let [l, t, r, b] = device.pixels;
        let mut out = Vec::new();
        for y in t..b {
            for x in l..r {
                out.push(shade(&device, paint.terms(), x, y));
            }
        }
        (out, device.pixels)
    }

    /// Dithering keeps every 8×8 block's mean within a quarter byte of the
    /// unquantised mean (zero-mean noise; rounding alone may be half a byte
    /// off over a flat-ish ramp),
    /// keeps colour ≤ alpha, keeps alpha's exact 0 and 1, and leaves a flat
    /// fill flat.
    #[test]
    fn dithering_preserves_means_validity_and_flatness() {
        let size = Size::new(64.0, 64.0);
        let ramp = Gradient::linear(Side::Right)
            .stop(Color::from_rgba(0.2, 0.3, 0.4, 0.0))
            .stop(Color::from_rgb(0.25, 0.32, 0.45));
        let (plain, _) = device_bytes(&ramp, size, false, [0.0, 0.0]);
        let (noisy, _) = device_bytes(&ramp, size, true, [0.0, 0.0]);
        assert_ne!(plain, noisy, "the dither does something");
        for by in 0..8 {
            for bx in 0..8 {
                for c in 0..4 {
                    let mean = |v: &[[u8; 4]]| {
                        let mut sum = 0.0;
                        for y in 0..8 {
                            for x in 0..8 {
                                sum += f64::from(v[(by * 8 + y) * 64 + bx * 8 + x][c]);
                            }
                        }
                        sum / 64.0
                    };
                    // Against the unquantised mean, which rounding alone
                    // misses by up to half a byte; dithering must be closer.
                    let _ = mean(&plain);
                    let mut exact = 0.0;
                    for y in 0..8 {
                        for x in 0..8 {
                            let p = [
                                i32::try_from(bx * 8 + x).unwrap(),
                                i32::try_from(by * 8 + y).unwrap(),
                            ];
                            exact += f64::from(unquantised(&ramp, size, p)[c]) * 255.0;
                        }
                    }
                    let exact = exact / 64.0;
                    assert!(
                        (mean(&noisy) - exact).abs() < 0.25,
                        "block {bx},{by} channel {c}: {} vs {exact}",
                        mean(&noisy)
                    );
                }
            }
        }
        for p in &noisy {
            assert!(p[0] <= p[3] && p[1] <= p[3] && p[2] <= p[3], "{p:?}");
        }
        // A flat fill, and an opaque one: untouched.
        let flat = solid(Color::from_rgba(0.3, 0.6, 0.2, 0.5));
        let (a, _) = device_bytes(&flat, size, false, [0.0, 0.0]);
        let (b, _) = device_bytes(&flat, size, true, [0.0, 0.0]);
        assert_eq!(a, b);
        let opaque = Gradient::linear(Side::Right)
            .stop(Color::BLACK)
            .stop(Color::WHITE);
        let (o, _) = device_bytes(&opaque, size, true, [0.0, 0.0]);
        assert!(o.iter().all(|p| p[3] == 255));
    }

    /// Moved by whole device pixels, the dithered bytes move with it.
    #[test]
    fn the_dither_moves_with_the_content() {
        let size = Size::new(32.0, 16.0);
        let ramp = Gradient::linear(Side::Right)
            .stop(Color::BLACK)
            .stop(Color::WHITE);
        let (a, _) = device_bytes(&ramp, size, true, [0.0, 0.0]);
        let (b, pixels) = device_bytes(&ramp, size, true, [5.0, 3.0]);
        assert_eq!(pixels, [5, 3, 37, 19]);
        assert_eq!(a, b);
    }

    /// A layer holding a dithered gradient shows the same bytes as the
    /// gradient drawn directly: nothing dithers twice.
    #[test]
    fn a_recorded_gradient_is_not_dithered_again() {
        let ramp = || {
            Gradient::linear(Side::Right)
                .stop(Color::from_rgb(0.1, 0.2, 0.3))
                .stop(Color::from_rgb(0.12, 0.25, 0.31))
        };
        let direct: crate::Element<'_, ()> = gradient(ramp()).width(60).height(20).into();
        let mut a = Harness::new(Size::new(60.0, 20.0), direct);
        a.frame(Instant::now());
        let cache = TextureCache::new();
        let recorded: crate::Element<'_, ()> =
            Layer::with_cache(cache.clone(), gradient(ramp()).width(60).height(20)).into();
        let mut b = Harness::new(Size::new(60.0, 20.0), recorded);
        b.frame(Instant::now());
        let (sa, sb) = (a.screenshot(1.0), b.screenshot(1.0));
        for y in 0..20 {
            for x in 0..60 {
                assert_eq!(sa.pixel(x, y), sb.pixel(x, y), "{x},{y}");
            }
        }
    }

    /// Removing a gradient from a cached layer's content clears it: the
    /// removed fill tells the layer its own region, with no application
    /// invalidation.
    #[test]
    fn a_removed_gradient_clears_its_region() {
        let cache = TextureCache::new();
        let element = |with: bool| -> crate::Element<'_, ()> {
            let inner: crate::Element<'_, ()> = if with {
                gradient(solid(Color::BLACK)).width(20).height(20).into()
            } else {
                iced::widget::space().width(20).height(20).into()
            };
            Layer::with_cache(cache.clone(), container(inner).padding(10)).into()
        };
        let mut harness = Harness::new(Size::new(40.0, 40.0), element(true));
        harness.frame(Instant::now());
        assert_eq!(harness.screenshot(1.0).pixel(20, 20), [0, 0, 0, 255]);
        let mut harness = harness.rebuild(element(false));
        harness.frame(Instant::now());
        assert_eq!(
            harness.screenshot(1.0).pixel(20, 20),
            [255; 4],
            "the fill is gone"
        );
    }
}

/// Lines measured far from their stops: `red −1e9px, blue 0, green
/// 100px` with a hint and a hard stop, and stops through 1 100 units after
/// it; a repeat whose first stop is 2³⁰ units away; hinted stripes 1e9
/// from theirs; and a ring (measured from its centre, which cannot move).
fn distant_lines() -> Vec<(&'static str, Gradient)> {
    use iced_animate::gradient::LineOffset as At;
    let (red, blue, green) = (
        Color::from_rgb(1.0, 0.0, 0.0),
        Color::from_rgb(0.0, 0.0, 1.0),
        Color::from_rgb(0.0, 0.5, 0.0),
    );
    let colours = [green, blue, Color::WHITE, Color::BLACK, red];
    let mut long = Gradient::linear(Side::Right)
        .stop_at(red, At::px(-1e9))
        .stop_at(blue, At::px(0.0))
        .hint(At::px(30.0))
        .stop_at(Color::WHITE, At::px(55.0))
        .stop_at(Color::BLACK, At::px(55.0))
        .stop_at(green, At::px(100.0));
    for k in 1..11_u8 {
        let x = f32::from(k) * 100.0;
        long = long
            .stop_at(colours[usize::from(k) % 5], At::px(x + 37.0))
            .stop_at(colours[usize::from(k + 1) % 5], At::px(x + 37.0))
            .hint(At::px(x + 60.0));
    }
    let first = -(2f32.powi(30));
    let mut repeat = Gradient::linear(iced_core::Degrees(100.0)).stop_at(colours[0], At::px(first));
    for k in 1..15 {
        repeat = repeat.stop(colours[k % 5]);
    }
    let repeat = repeat
        .stop_at(colours[0], At::px(first + 128.0))
        .with_repeating(true);
    let stripes = Gradient::linear(Side::Right)
        .stop_at(Color::BLACK, At::px(-1e9))
        .stop_at(Color::BLACK, At::px(-1e9 + 64.0))
        .hint(At::px(-1e9 + 80.0))
        .stop_at(Color::WHITE, At::px(-1e9 + 128.0))
        .with_repeating(true);
    let ring = Gradient::radial(iced_animate::gradient::RadialShape::circle(
        iced_animate::gradient::CircleSize::Radius(iced_animate::values::LengthPercentage::px(
            300.0,
        )),
    ))
    .stop(Color::BLACK)
    .stop_at(Color::WHITE, At::px(100.0))
    .stop_at(red, At::px(100.0))
    .with_repeating(true);
    vec![
        ("the reviewer's, with stops after", long),
        ("a repeat 2^30 away", repeat),
        ("hinted stripes 1e9 away", stripes),
        ("a ring", ring),
    ]
}

/// Origin independence: a 1 200×40 paint (its box from 700 units left of
/// it, dithered and not) measured from points anywhere from 5 000 pixels
/// left of it to 4 000 right draws every pixel within a level of the
/// software raster's own (`f32` rounding of a colour measured from
/// elsewhere may flip one rounding); and that raster is the same bytes
/// whole or split anywhere (exact: each pixel is measured from its own
/// cell).
#[test]
fn moving_the_point_a_paint_is_measured_from_keeps_its_pixels() {
    let shape = Rectangle::with_size(Size::new(1200.0, 40.0));
    let gradient_box = Rectangle::new(Point::new(-700.0, 0.0), Size::new(4000.0, 40.0));
    for (name, g) in distant_lines() {
        for dither in [false, true] {
            let resolved = Arc::new(g.resolve(gradient_box.size()).unwrap());
            let paint = GradientPaint::new(resolved, shape)
                .with_gradient_box(gradient_box)
                .with_dither(dither);
            let device = paint.device(1.0, [0.0, 0.0]).unwrap();
            let whole = device.shade_rect(paint.terms(), [0, 0, 1200, 40], Encoding::Srgb);
            // Split anywhere: the same bytes.
            for cut in [1, 255, 256, 517, 1199] {
                let left = device.shade_rect(paint.terms(), [0, 0, cut, 40], Encoding::Srgb);
                let right = device.shade_rect(paint.terms(), [cut, 0, 1200, 40], Encoding::Srgb);
                for y in 0..40_usize {
                    let w = cut as usize;
                    let row = [
                        &left[y * w..(y + 1) * w],
                        &right[y * (1200 - w)..(y + 1) * (1200 - w)],
                    ]
                    .concat();
                    assert_eq!(
                        row,
                        whole[y * 1200..(y + 1) * 1200],
                        "{name}: cut at {cut}, row {y}"
                    );
                }
            }
            for near in [
                [-5000.0, 20.0],
                [0.0, 0.0],
                [600.0, 20.0],
                [1199.0, 39.0],
                [4000.0, -3000.0],
            ] {
                let draw = device.draw(paint.terms(), Encoding::Srgb, near);
                for y in [0, 7, 20, 39] {
                    for x in 0..1200 {
                        let p_rel = [
                            (f64::from(x) + 0.5 - near[0]) as f32,
                            (f64::from(y) + 0.5 - near[1]) as f32,
                        ];
                        let got = match draw.store.shade(&draw.params, p_rel, &mut |_| [0.0; 4]) {
                            None => [0; 4],
                            Some((color, flat)) => {
                                let noise = (device.dither && !flat).then(|| device.noise(x, y));
                                dither::quantise(color, noise, device.storage)
                            }
                        };
                        let want = whole[y as usize * 1200 + x as usize];
                        let most = (0..4).map(|c| got[c].abs_diff(want[c])).max().unwrap_or(0);
                        assert!(
                            most <= 1,
                            "{name} (dither {dither}) from {near:?}: pixel ({x}, {y}) {got:?} vs {want:?}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn gradient_layer_marks_gradient_anim_as_paint_tier() {
    let motion = iced_animate::Motion::new();
    let g = Gradient::linear(Side::Right)
        .stop(Color::BLACK)
        .stop(Color::WHITE);
    let anim = motion.to(
        iced_animate::MotionKey::unique(),
        iced_animate::Curve::default(),
        g,
    );
    let _layer = gradient(anim.clone());
    assert_eq!(anim.tier(), Some(iced_animate::Tier::Paint));
}

#[test]
fn far_translated_rects_keep_pixel_accuracy_in_device_and_device_rect() {
    let g = Gradient::linear(Side::Right)
        .stop(Color::BLACK)
        .stop(Color::WHITE);
    let resolved = Arc::new(g.resolve(Size::new(10.0, 10.0)).unwrap());
    // At x = 16_777_220.0 (exact in f32) with scale 1.5 and exact offset
    // -25_165_830.0, f32 rounds `(x + 10.0) * 1.5 = 25_165_845` down to
    // 25_165_844 (losing a pixel), and `x + 1.0` collapses to `x` entirely;
    // computing in f64 preserves exact [0, 15] and [0, 2] device bounds.
    let shape = Rectangle::new(
        iced_core::Point::new(16_777_220.0, 0.0),
        Size::new(10.0, 10.0),
    );
    let offset = [-25_165_830.0_f32, 0.0];
    let device = GradientPaint::new(Arc::clone(&resolved), shape)
        .device(1.5, offset)
        .expect("drawable");
    assert_eq!(device.pixels, [0, 0, 15, 15]);
    assert_eq!(device_rect(shape, 1.5, offset), [0, 0, 15, 15]);

    let thin = Rectangle::new(
        iced_core::Point::new(16_777_220.0, 0.0),
        Size::new(1.0, 10.0),
    );
    let device_thin = GradientPaint::new(resolved, thin)
        .device(1.5, offset)
        .expect("1px rect at 2^24 must not collapse in f64");
    assert_eq!(device_thin.pixels, [0, 0, 2, 15]);
    assert_eq!(device_rect(thin, 1.5, offset), [0, 0, 2, 15]);
}

#[test]
fn state_resolve_handles_invalid_gradient_without_panicking() {
    let state = State::default();
    let invalid = Gradient::linear(Side::Right); // no stops -> Err(Invalid::NoStops)
    let mix = GradientMix::single(invalid);
    assert!(state.resolve(&mix, Size::new(100.0, 50.0)).is_none());
}
