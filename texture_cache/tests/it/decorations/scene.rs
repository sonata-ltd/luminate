//! Scene and `Layer` integration tests for `DecorationLayer` / `decoration(..)`
//! and direct `DecorationRenderer::draw_decoration` usage inside custom
//! widgets.

use std::time::Duration;

use iced::advanced::layout;
use iced::advanced::renderer;
use iced::advanced::widget::{Tree, Widget, tree};
use iced::widget::{column, container, space};
use iced::{Color, Degrees, Element, Length, Point, Rectangle, Size, Vector, mouse};
use iced_animate::compositing::{
    BlendMode, ClipPath, Isolation, MaskLayer, MaskList, Position, ShapeRadius,
};
use iced_animate::filter::{Filter, FilterList};
use iced_animate::gradient::{Gradient, Side};
use iced_animate::shadow::BoxShadow;
use iced_animate::testing::FrameClock;
use iced_animate::transform::TransformList;
use iced_animate::transform::scene::TransformStyle;
use iced_animate::values::LengthPercentage;
use iced_animate::{Curve, Motion, TimingFunction, key};
use iced_texture_cache::effect::Backdrop;
use iced_texture_cache::{
    Corners, DashPattern, DecorationCache, DecorationLine, DecorationPaint, DecorationRenderer,
    DecorationStyle, FrameTarget, Renderer, StrokeCap, TextureCache, TextureRenderer, Wave,
    decoration, layer, stack,
};
use luminate_testkit::tolerance::{EXACT, GPU_VS_REFERENCE, assert_close, assert_exact, pixel};

use super::{El, RestoreForceTiles, Window, at, solid};

/// Verifies `DecorationLayer` inside `Layer` across `live_at_rest`
/// (`DisplayList` capture & replay), cached (`live_at_rest(false)`), and
/// `force_tiles(true)`, plus direct `TextureRenderer::capture` / `replay`.
pub(super) fn assert_decoration_in_layer_display_list_cached_and_tiled(
    make_renderer: impl Fn() -> Renderer,
    label: &str,
) {
    let win_size = Size::new(120.0, 64.0);
    let bg = Color::WHITE;
    let ink = Color::from_rgb8(24, 64, 190);
    let line = DecorationLine::wavy(3.0, ink)
        .with_style(DecorationStyle::wavy_with(
            Wave::new(16.0, 6.0).with_phase(0.15),
        ))
        .with_cap(StrokeCap::Round);

    let content = || -> El<'static> {
        container(at(
            decoration(line.clone()).width(96).height(24),
            12.0,
            20.0,
        ))
        .width(120)
        .height(64)
        .into()
    };

    // 1. Direct widget (no outer Layer) as ground truth.
    let mut win_direct = Window::new(make_renderer(), win_size, bg);
    let direct = win_direct.frame(content());

    // 2. Inside Layer with live_at_rest(true) -> DisplayList capture & replay.
    let mut win_live = Window::new(make_renderer(), win_size, bg);
    let live_root = || -> El<'static> { layer(content()).live_at_rest(true).into() };
    let live_1 = win_live.frame(live_root());
    let live_2 = win_live.frame(live_root());
    assert_close(
        &live_1,
        &direct,
        GPU_VS_REFERENCE,
        &format!("{label} live_at_rest frame 1 vs direct"),
    );
    assert_exact(
        &live_2,
        &live_1,
        &format!("{label} live_at_rest idle replay must be byte-identical"),
    );

    // 3. Inside Layer cached (`live_at_rest(false)`).
    let mut win_cached = Window::new(make_renderer(), win_size, bg);
    let cached_root = || -> El<'static> { layer(content()).live_at_rest(false).into() };
    let cached_1 = win_cached.frame(cached_root());
    let cached_2 = win_cached.frame(cached_root());
    assert_close(
        &cached_1,
        &direct,
        GPU_VS_REFERENCE,
        &format!("{label} cached layer frame 1 vs direct"),
    );
    assert_exact(
        &cached_2,
        &cached_1,
        &format!("{label} cached layer idle frame must be byte-identical"),
    );

    // 4. Inside Layer with `force_tiles(true)` -> tiled recording & replay.
    {
        let _guard = RestoreForceTiles::set(true);
        let mut win_tiled = Window::new(make_renderer(), win_size, bg);
        let tiled = win_tiled.frame(layer(content()).live_at_rest(false));
        assert_close(
            &tiled,
            &direct,
            GPU_VS_REFERENCE,
            &format!("{label} force_tiles layer vs direct"),
        );
    }

    // 5. Explicit `TextureRenderer::capture` & `replay` preserves replayability.
    let mut renderer = make_renderer();
    let phys = Size::new(120_u32, 64_u32);
    let target = FrameTarget::new(phys, 1.0).expect("target");
    let paint = DecorationPaint::horizontal(line, Point::new(12.0, 32.0), 96.0);
    let cache = DecorationCache::new();

    renderer.begin_frame(target).expect("begin_frame");
    renderer.draw_decoration(&paint, &cache);
    let baseline = renderer.screenshot_frame(target, bg).expect("shot");

    renderer.begin_frame(target).expect("begin_frame");
    let list = renderer.capture(|r| {
        r.draw_decoration(&paint, &cache);
    });
    assert!(
        list.is_replayable(),
        "{label}: DisplayList containing draw_decoration must be replayable"
    );
    assert!(renderer.replay(&list), "{label}: replay must succeed");
    let replayed = renderer.screenshot_frame(target, bg).expect("shot");
    assert_close(
        &replayed,
        &baseline,
        EXACT,
        &format!("{label}: replayed DisplayList must match direct draw"),
    );
}

/// Verifies `DecorationLayer` binds at `Tier::Paint` (no layout invalidation),
/// selectively invalidates its enclosing `Layer` region across `Wave` phase,
/// thickness, and colour animation, and clears cleanly when dropped.
pub(super) fn assert_tier_paint_selective_invalidation_and_drop(
    make_renderer: impl Fn() -> Renderer,
    label: &str,
) {
    let win_size = Size::new(120.0, 80.0);
    let w = win_size.width as u32;
    let bg = Color::WHITE;
    let cache = TextureCache::new();
    let mut win = Window::new(make_renderer(), win_size, bg);

    let motion = Motion::new();
    let mut clock = FrameClock::new(&motion);
    let k = key!();
    let curve = Curve::ease(TimingFunction::Linear, Duration::from_millis(200));

    let from = DecorationLine::wavy(2.0, Color::from_rgb8(20, 40, 220)).with_style(
        DecorationStyle::wavy_with(Wave::new(20.0, 4.0).with_phase(0.0)),
    );
    let to = DecorationLine::wavy(5.0, Color::from_rgb8(220, 30, 30)).with_style(
        DecorationStyle::wavy_with(Wave::new(20.0, 10.0).with_phase(0.5)),
    );

    let _ = motion.to(k, &curve, from);
    let anim = motion.to(k, &curve, to);

    // Sibling solid badge in the top band + animated DecorationLayer below it
    // inside the same cached `Layer`.
    let view = |with_dec: bool| -> El<'static> {
        let mut col = column![solid(Color::from_rgb8(20, 160, 60), 120.0, 16.0)];
        if with_dec {
            col = col.push(decoration(&anim).width(120).height(48));
        } else {
            col = col.push(space().width(120).height(48));
        }
        layer(col).cache(cache.clone()).live_at_rest(false).into()
    };

    // Frame 0: initial blue wave.
    let frame0 = win.frame_at(clock.now(), view(true));
    // Verify sibling green badge rendered intact.
    let badge_px = pixel(&frame0, w, 60, 8);
    assert!(
        badge_px[1] > 140 && badge_px[0] < 40,
        "{label}: sibling green badge missing at frame 0: {badge_px:?}"
    );

    // Advance halfway: Tier::Paint animation must NOT trigger layout invalidation.
    let mid_status = clock.run(6);
    assert!(
        mid_status.animating,
        "{label}: animation should still be active"
    );
    assert!(
        !mid_status.layout_invalid,
        "{label}: DecorationLayer animation must stay Tier::Paint (no layout invalidation)"
    );
    let frame_mid = win.frame_at(clock.now(), view(true));
    assert_ne!(
        frame_mid, frame0,
        "{label}: mid-flight wave/thickness/colour change must repaint enclosing Layer"
    );

    // Advance to rest: settled red wave with phase 0.5 and larger amplitude.
    let _ = clock.run_until_settled();
    let frame_end = win.frame_at(clock.now(), view(true));
    assert_ne!(
        frame_end, frame_mid,
        "{label}: settled wave must differ from mid-flight frame"
    );

    // Check that the decoration band (y in 20..60) contains strongly red pixels
    // and that the sibling green badge stayed untouched.
    let has_red_ink = (20..60).any(|py| {
        (10..110).any(|px| {
            let p = pixel(&frame_end, w, px, py);
            p[0] > 180 && p[1] < 80 && p[2] < 80
        })
    });
    assert!(
        has_red_ink,
        "{label}: settled red wavy decoration must appear inside enclosing Layer"
    );
    let badge_after = pixel(&frame_end, w, 60, 8);
    assert!(
        badge_after[1] > 140 && badge_after[0] < 40,
        "{label}: sibling badge corrupted after selective invalidation: {badge_after:?}"
    );

    // Drop the DecorationLayer: `State::drop` must invalidate its region so zero
    // ghost pixels remain in the decoration band.
    let frame_dropped = win.frame_at(clock.now() + Duration::from_millis(16), view(false));
    for py in 20..60 {
        for px in 0..w {
            let p = pixel(&frame_dropped, w, px, py);
            assert_eq!(
                p,
                [255, 255, 255, 255],
                "{label}: ghost pixel left after DecorationLayer Drop at ({px}, {py}): {p:?}"
            );
        }
    }
    // Sibling badge still intact after drop.
    let badge_final = pixel(&frame_dropped, w, 60, 8);
    assert!(
        badge_final[1] > 140 && badge_final[0] < 40,
        "{label}: sibling badge lost after DecorationLayer drop: {badge_final:?}"
    );
}

/// Verifies `DecorationLayer` inside `Layer::isolation(Isolation::Isolate)`
/// combined with `mix_blend_mode` and `Backdrop::root()` (`in_isolation` path)
/// for both standard strokes and `ext_dash` (>16 segments).
pub(super) fn assert_decoration_in_isolation_with_blend_and_root_backdrop(
    make_renderer: impl Fn() -> Renderer,
    label: &str,
) {
    let win_size = Size::new(120.0, 96.0);
    let w = win_size.width as u32;
    let bg = Color::WHITE;
    let outer_red = Color::from_rgb8(230, 30, 30);
    let dec_blue = Color::from_rgb8(30, 80, 230);
    let blend_green = Color::from_rgb8(40, 220, 40);

    let ext_pat = DashPattern::new([
        4.0, 2.0, 6.0, 2.0, 3.0, 2.0, 5.0, 2.0, 4.0, 2.0, 2.0, 2.0, 6.0, 2.0, 3.0, 2.0, 5.0, 2.0,
    ]);

    let build_scene = |isolated: bool| -> El<'static> {
        // Group contains:
        // - top half: a thick blue decoration + green Multiply overlay (blending
        //   against the decoration, NOT against the outer red when isolated!),
        // - bottom band: a backdrop_filter(Invert) pane reading Backdrop::root()
        //   (which must STILL see through Isolation::Isolate to invert outer_red -> cyan!),
        // - middle band: an ext_dash (>16 segments) decoration inside the same
        //   isolated scope.
        let group_content = stack![
            space().width(120).height(96),
            at(
                decoration(DecorationLine::solid(24.0, dec_blue))
                    .width(96)
                    .height(24),
                12.0,
                12.0
            ),
            at(
                layer(solid(blend_green, 96.0, 24.0)).mix_blend_mode(BlendMode::Multiply),
                12.0,
                12.0
            ),
            at(
                decoration(
                    DecorationLine::dashed(6.0, dec_blue)
                        .with_style(DecorationStyle::dashed_with_pattern(ext_pat.clone())),
                )
                .width(96)
                .height(10),
                12.0,
                46.0
            ),
            at(
                layer(space().width(96).height(24))
                    .backdrop(Backdrop::root())
                    .backdrop_filter(FilterList::from(Filter::Invert(1.0))),
                12.0,
                64.0
            ),
        ];

        let group = layer(group_content)
            .isolation(if isolated {
                Isolation::Isolate
            } else {
                Isolation::Auto
            })
            .live_at_rest(false);

        stack![solid(outer_red, 120.0, 96.0), group].into()
    };

    let mut win_iso = Window::new(make_renderer(), win_size, bg);
    let iso = win_iso.frame(build_scene(true));

    // 1. Inside the decoration+Multiply region (y = 24, x = 60):
    //    dec_blue (30, 80, 230) multiplied by blend_green (40, 220, 40) -> dark green
    //    (~5, ~69, ~36). It must NOT show bright red or pure green.
    let blended = pixel(&iso, w, 60, 24);
    assert!(
        blended[0] < 30 && blended[1] > 40 && blended[1] < 110 && blended[2] < 60,
        "{label} isolated decoration + Multiply blend mismatch at (60, 24): {blended:?}"
    );

    // 2. Outside the decoration band inside the isolated group where nothing was
    //    painted (e.g. y = 4, x = 60): outer red shows cleanly through.
    let outside = pixel(&iso, w, 60, 4);
    assert!(
        outside[0] > 200 && outside[1] < 50 && outside[2] < 50,
        "{label} outer red should show around isolated group at (60, 4): {outside:?}"
    );

    // 3. The ext_dash stroke at y = 51 inside the isolated group must have both
    //    blue dashes and red gaps (preserving the open isolation scope!).
    let has_blue_dash = (14..104).any(|px| {
        let p = pixel(&iso, w, px, 51);
        p[2] > 180 && p[0] < 60
    });
    let has_red_gap = (14..104).any(|px| {
        let p = pixel(&iso, w, px, 51);
        p[0] > 180 && p[2] < 60
    });
    assert!(
        has_blue_dash && has_red_gap,
        "{label} ext_dash inside Isolation::Isolate must draw alternating blue dashes and red gaps"
    );

    // 4. Backdrop::root() with Invert(1.0) inside Isolation::Isolate must STILL
    //    see outer_red (230, 30, 30) and invert it to cyan (~25, 225, 225)!
    let backdrop_px = pixel(&iso, w, 60, 76);
    assert!(
        backdrop_px[0] < 60 && backdrop_px[1] > 190 && backdrop_px[2] > 190,
        "{label} Backdrop::root() inside Isolation::Isolate must see outer red -> cyan: {backdrop_px:?}"
    );
}

fn check_decoration_transform_clip_and_mask(
    make_renderer: &impl Fn() -> Renderer,
    win_size: Size,
    bg: Color,
    red: Color,
    blue: Color,
    label: &str,
) {
    let w = win_size.width as u32;

    // 1. Transform (rotate + scale) + border_radius + opacity.
    {
        let mut win = Window::new(make_renderer(), win_size, bg);
        let line = DecorationLine::wavy(4.0, blue)
            .with_style(DecorationStyle::wavy_with(Wave::new(16.0, 6.0)));
        let el: El<'static> = at(
            layer(decoration(line).width(80).height(40))
                .transform(TransformList::new().rotate(Degrees(20.0)).scale(1.2, 1.2))
                .border_radius(Corners::uniform(12.0, 12.0))
                .opacity(0.6)
                .live_at_rest(false),
            24.0,
            28.0,
        );
        let shot = win.frame(el);
        let has_faded_blue = shot
            .as_chunks::<4>()
            .0
            .iter()
            .any(|p| p[2] > 180 && p[0] > 60 && p[0] < 245 && p[2] > p[0].saturating_add(20));
        assert!(
            has_faded_blue,
            "{label}: transformed + rounded + opacity=0.6 DecorationLayer produced no faded blue pixels"
        );
    }

    // 2. clip_path (circle centred on the layer).
    {
        let mut win = Window::new(make_renderer(), win_size, bg);
        let line = DecorationLine::solid(12.0, red);
        let clip = ClipPath::circle(
            ShapeRadius::Length(LengthPercentage::px(20.0)),
            Position::center(),
        );
        let el: El<'static> = at(
            layer(decoration(line).width(96).height(48))
                .clip_path(clip)
                .live_at_rest(false),
            16.0,
            24.0,
        );
        let shot = win.frame(el);
        let centre = pixel(&shot, w, 64, 48);
        assert!(
            centre[0] > 190 && centre[1] < 60 && centre[2] < 60,
            "{label} clip_path centre pixel must be red: {centre:?}"
        );
        assert_eq!(
            pixel(&shot, w, 22, 48),
            [255, 255, 255, 255],
            "{label} clip_path must clip stroke outside circle"
        );
    }

    // 3. mask (left-to-right opaque->transparent gradient).
    {
        let mut win = Window::new(make_renderer(), win_size, bg);
        let line = DecorationLine::solid(12.0, blue);
        let grad = Gradient::linear(Side::Right)
            .stop(Color::from_rgba(0.0, 0.0, 0.0, 1.0))
            .stop(Color::from_rgba(0.0, 0.0, 0.0, 0.0));
        let masks = MaskList::from(MaskLayer::gradient(grad));
        let el: El<'static> = at(
            layer(decoration(line).width(96).height(48))
                .mask(masks)
                .live_at_rest(false),
            16.0,
            24.0,
        );
        let shot = win.frame(el);
        let left_px = pixel(&shot, w, 22, 48);
        let right_px = pixel(&shot, w, 106, 48);
        assert!(
            left_px[0] < 80 && left_px[2] > 180,
            "{label} mask left end must remain blue: {left_px:?}"
        );
        assert!(
            right_px[0] > 210 && right_px[1] > 210,
            "{label} mask right end must fade to white: {right_px:?}"
        );
    }
}

/// Verifies `DecorationLayer` inside `Layer` combined with `transform`
/// (`rotate`, `scale`), `border_radius`, `clip_path`, `mask`, `filter`,
/// `box_shadow`, `opacity`, `Preserve3d`, and `Backdrop::of` named snapshot.
pub(super) fn assert_decoration_with_layer_effects_and_3d(
    make_renderer: impl Fn() -> Renderer,
    label: &str,
) {
    let win_size = Size::new(128.0, 96.0);
    let w = win_size.width as u32;
    let bg = Color::WHITE;
    let red = Color::from_rgb8(220, 30, 30);
    let blue = Color::from_rgb8(25, 70, 220);

    check_decoration_transform_clip_and_mask(&make_renderer, win_size, bg, red, blue, label);

    // 4. filter (Invert) + box_shadow on a Layer containing a DecorationLayer.
    {
        let mut win = Window::new(make_renderer(), win_size, bg);
        let line = DecorationLine::solid(10.0, red);
        let el: El<'static> = at(
            layer(decoration(line).width(80).height(32))
                .filter(FilterList::from(Filter::Invert(1.0)))
                .box_shadow(
                    BoxShadow::new(Vector::new(0.0, 10.0), Color::from_rgba(0.9, 0.1, 0.1, 0.8))
                        .with_blur_radius(6.0),
                )
                .live_at_rest(false),
            24.0,
            24.0,
        );
        let shot = win.frame(el);
        let centre = pixel(&shot, w, 64, 40);
        assert!(
            centre[0] < 60 && centre[1] > 190 && centre[2] > 190,
            "{label} filter(Invert) on red decoration must produce cyan: {centre:?}"
        );
        let shadow_px = pixel(&shot, w, 64, 62);
        assert!(
            shadow_px[0] < 220 && shadow_px[1] > shadow_px[0] && shadow_px[2] > shadow_px[0],
            "{label} outer box_shadow beneath DecorationLayer must render inverted cyan tint: {shadow_px:?}"
        );
    }

    // 5. TransformStyle::Preserve3d: decoration on a 3D-rotated plane.
    {
        let mut win = Window::new(make_renderer(), win_size, bg);
        let line =
            DecorationLine::double(4.0, blue).with_style(DecorationStyle::double_with_gap(6.0));
        let plane = layer(decoration(line).width(80).height(40))
            .transform(TransformList::new().rotate_y(Degrees(35.0)))
            .live_at_rest(false);
        let scene = at(
            layer(plane)
                .perspective(400.0)
                .transform_style(TransformStyle::Preserve3d),
            24.0,
            28.0,
        );
        let shot = win.frame(scene);
        let has_blue = shot
            .as_chunks::<4>()
            .0
            .iter()
            .any(|p| p[2] > 170 && p[0] < 100);
        assert!(
            has_blue,
            "{label}: Preserve3d plane containing DecorationLayer must draw visible blue ink"
        );
    }

    // 6. Named snapshot (`Backdrop::of(source)`).
    {
        let mut win = Window::new(make_renderer(), win_size, bg);
        let source = TextureCache::new();
        let line = DecorationLine::solid(16.0, red);
        let build = || -> El<'static> {
            stack![
                layer(at(
                    decoration(line.clone()).width(96).height(32),
                    16.0,
                    32.0
                ))
                .cache(source.clone())
                .live_at_rest(false),
                at(
                    layer(space().width(48).height(48))
                        .backdrop(Backdrop::of(source.clone()))
                        .backdrop_filter(FilterList::from(Filter::Invert(1.0))),
                    40.0,
                    24.0,
                ),
            ]
            .into()
        };
        let _ = win.frame(build());
        let shot = win.frame(build());
        let reader_px = pixel(&shot, w, 64, 48);
        assert!(
            reader_px[0] < 70 && reader_px[1] > 180 && reader_px[2] > 180,
            "{label} Backdrop::of named snapshot over red decoration must invert to cyan: {reader_px:?}"
        );
        let outside_px = pixel(&shot, w, 24, 48);
        assert!(
            outside_px[0] > 190 && outside_px[1] < 60 && outside_px[2] < 60,
            "{label} source decoration outside named reader must remain red: {outside_px:?}"
        );
    }
}

/// Custom widget exercising the `iced-css` integration pattern: directly calls
/// [`DecorationRenderer::draw_decoration`] inside nested `renderer.with_layer`
/// clips while retaining per-stroke [`DecorationCache`] slots in widget state.
struct CustomCssDecoratedText {
    paints: Vec<(DecorationPaint, Option<Rectangle>)>,
}

#[derive(Default)]
struct CustomCssState {
    caches: Vec<DecorationCache>,
}

impl<Message, Theme, R> Widget<Message, Theme, R> for CustomCssDecoratedText
where
    R: DecorationRenderer,
{
    fn tag(&self) -> tree::Tag {
        tree::Tag::of::<CustomCssState>()
    }

    fn state(&self) -> tree::State {
        tree::State::new(CustomCssState {
            caches: (0..self.paints.len())
                .map(|_| DecorationCache::new())
                .collect(),
        })
    }

    fn size(&self) -> Size<Length> {
        Size::new(Length::Fill, Length::Fill)
    }

    fn layout(&mut self, _: &mut Tree, _: &R, limits: &layout::Limits) -> layout::Node {
        layout::Node::new(limits.max())
    }

    fn draw(
        &self,
        tree: &Tree,
        renderer: &mut R,
        _: &Theme,
        _: &renderer::Style,
        layout: layout::Layout<'_>,
        _: mouse::Cursor,
        _: &Rectangle,
    ) {
        let state = tree.state.downcast_ref::<CustomCssState>();
        let bounds = layout.bounds();
        // Outer clip leaving a 10 px margin around the widget.
        let outer_clip = Rectangle::new(
            Point::new(bounds.x + 10.0, bounds.y + 10.0),
            Size::new(
                (bounds.width - 20.0).max(0.0),
                (bounds.height - 20.0).max(0.0),
            ),
        );
        renderer.with_layer(outer_clip, |r| {
            for ((paint, inner_clip), cache) in self.paints.iter().zip(&state.caches) {
                if let Some(clip) = inner_clip {
                    r.with_layer(*clip, |inner| {
                        inner.draw_decoration(paint, cache);
                    });
                } else {
                    r.draw_decoration(paint, cache);
                }
            }
        });
    }
}

/// Verifies direct [`DecorationRenderer::draw_decoration`] inside a custom
/// widget (`iced-css` pattern) with nested clips, multiple decoration styles
/// (including `ext_dash`), and `DecorationCache` reuse across frames.
pub(super) fn assert_custom_widget_decoration_renderer_integration(
    make_renderer: impl Fn() -> Renderer,
    label: &str,
) {
    let win_size = Size::new(128.0, 80.0);
    let w = win_size.width as u32;
    let bg = Color::WHITE;
    let red = Color::from_rgb8(210, 30, 30);
    let blue = Color::from_rgb8(25, 70, 210);
    let green = Color::from_rgb8(20, 150, 50);

    let ext_pat = DashPattern::new([
        3.0, 2.0, 4.0, 2.0, 2.0, 2.0, 5.0, 2.0, 3.0, 2.0, 6.0, 2.0, 2.0, 2.0, 4.0, 2.0, 3.0, 2.0,
    ]);

    let make_widget = || -> El<'static> {
        let paints = vec![
            // 1. Wavy underline extending from x=0..128, clipped by outer_clip [10..118]
            //    and an inner clip [24..104] -> nothing may appear outside [24..104].
            (
                DecorationPaint::horizontal(
                    DecorationLine::wavy(3.0, red)
                        .with_style(DecorationStyle::wavy_with(Wave::new(14.0, 4.0))),
                    Point::new(0.0, 24.0),
                    128.0,
                ),
                Some(Rectangle::new(
                    Point::new(24.0, 14.0),
                    Size::new(80.0, 20.0),
                )),
            ),
            // 2. Double overline clipped only by outer_clip [10..118].
            (
                DecorationPaint::horizontal(
                    DecorationLine::double(2.0, blue)
                        .with_style(DecorationStyle::double_with_gap(4.0)),
                    Point::new(0.0, 44.0),
                    128.0,
                ),
                None,
            ),
            // 3. Overflow ext_dash (>16 segments) clipped by inner clip [20..108].
            (
                DecorationPaint::horizontal(
                    DecorationLine::dashed(4.0, green)
                        .with_style(DecorationStyle::dashed_with_pattern(ext_pat.clone())),
                    Point::new(0.0, 62.0),
                    128.0,
                ),
                Some(Rectangle::new(
                    Point::new(20.0, 56.0),
                    Size::new(88.0, 12.0),
                )),
            ),
        ];
        Element::new(CustomCssDecoratedText { paints })
    };

    let mut win = Window::new(make_renderer(), win_size, bg);
    let frame1 = win.frame(make_widget());
    let frame2 = win.frame(make_widget());

    // Second frame reuses widget-owned `DecorationCache` slots and must be byte-identical.
    assert_exact(
        &frame2,
        &frame1,
        &format!("{label}: custom widget idle frame with DecorationCache must be byte-identical"),
    );

    // 1. Wavy red underline must appear inside [24..104] and be strictly clipped outside.
    let wavy_inside = (28..100).any(|px| {
        (18..30).any(|py| {
            let p = pixel(&frame1, w, px, py);
            p[0] > 180 && p[1] < 80 && p[2] < 80
        })
    });
    assert!(
        wavy_inside,
        "{label}: custom widget wavy underline missing inside clip"
    );
    for px in [4_u32, 16, 110, 122] {
        for py in 18..30 {
            assert_eq!(
                pixel(&frame1, w, px, py),
                [255, 255, 255, 255],
                "{label}: wavy underline leaked past nested clip at ({px}, {py})"
            );
        }
    }

    // 2. Double blue overline must appear at x=16..112 (inside outer_clip [10..118])
    //    and be strictly clipped at x=4 and x=122.
    let double_inside = (40..49).any(|py| {
        let p = pixel(&frame1, w, 64, py);
        p[2] > 180 && p[0] < 80
    });
    assert!(double_inside, "{label}: custom widget double line missing");
    assert_eq!(pixel(&frame1, w, 4, 41), [255, 255, 255, 255]);
    assert_eq!(pixel(&frame1, w, 122, 41), [255, 255, 255, 255]);

    // 3. Overflow green ext_dash must appear inside [20..108] and be clipped outside.
    let green_dash_inside = (24..104).any(|px| {
        let p = pixel(&frame1, w, px, 62);
        p[1] > 120 && p[0] < 80
    });
    assert!(
        green_dash_inside,
        "{label}: custom widget ext_dash missing inside clip"
    );
    assert_eq!(pixel(&frame1, w, 14, 62), [255, 255, 255, 255]);
    assert_eq!(pixel(&frame1, w, 114, 62), [255, 255, 255, 255]);
}

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_decoration_in_layer_display_list_cached_and_tiled() {
    assert_decoration_in_layer_display_list_cached_and_tiled(
        luminate_testkit::gpu::tiny_skia,
        "tiny-skia",
    );
}

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_tier_paint_selective_invalidation_and_drop() {
    assert_tier_paint_selective_invalidation_and_drop(
        luminate_testkit::gpu::tiny_skia,
        "tiny-skia",
    );
}

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_decoration_in_isolation_with_blend_and_root_backdrop() {
    assert_decoration_in_isolation_with_blend_and_root_backdrop(
        luminate_testkit::gpu::tiny_skia,
        "tiny-skia",
    );
}

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_decoration_with_layer_effects_and_3d() {
    assert_decoration_with_layer_effects_and_3d(luminate_testkit::gpu::tiny_skia, "tiny-skia");
}

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_custom_widget_decoration_renderer_integration() {
    assert_custom_widget_decoration_renderer_integration(
        luminate_testkit::gpu::tiny_skia,
        "tiny-skia",
    );
}
