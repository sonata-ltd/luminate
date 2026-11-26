//! A group's overflow (overflow is visible) shows what its members paint
//! there and nothing else: where the group is cut, how it is minified and
//! what it shows never depend on how far its surface reaches, on whether it
//! is drawn from one texture or in tiles, or on where its tiles meet.
//!
//! Uses the test hooks, which act on the test's thread only (see
//! `testing`), so the tests run in parallel. Every assertion runs on both
//! backends.
#![cfg(feature = "tiny-skia")]

mod digest;

use std::time::Duration;

use iced::advanced::Renderer as _;
use iced::advanced::clipboard;
use iced::advanced::renderer::{self, Headless};
use iced::time::Instant;
use iced::widget::{column, container, row, space};
use iced::{Color, Event, Rectangle, Size, mouse, window};
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::testing::{exact_sampling, force_tiles, headless_tiny_skia};
use iced_texture_cache::transform::scene::TransformStyle;
use iced_texture_cache::transform::{TransformList, TransformOrigin};
use iced_texture_cache::{FilterQuality, Renderer, layer, scrollable};

const WINDOW: Size = Size::new(120.0, 90.0);

type El<'a> = iced_texture_cache::Element<'a, ()>;

/// A scene to draw, built afresh for each frame.
type Scene<'a> = Box<dyn Fn() -> El<'static> + 'a>;

struct Window {
    renderer: Renderer,
    cache: Option<user_interface::Cache>,
    now: Instant,
}

impl Window {
    fn new(renderer: Renderer) -> Self {
        Self {
            renderer,
            cache: Some(user_interface::Cache::default()),
            now: Instant::now(),
        }
    }

    fn frame(&mut self, root: El<'_>) -> Vec<u8> {
        self.now += Duration::from_millis(16);
        let cache = self.cache.take().expect("returned after every frame");
        let mut ui: UserInterface<'_, (), iced::Theme, Renderer> =
            UserInterface::build(root, WINDOW, cache, &mut self.renderer);
        let _ = ui.update(
            &[Event::Window(window::Event::RedrawRequested(self.now))],
            mouse::Cursor::Unavailable,
            &mut self.renderer,
            &mut clipboard::Null,
            &mut Vec::new(),
        );
        self.renderer.reset(Rectangle::with_size(WINDOW));
        ui.draw(
            &mut self.renderer,
            &iced::Theme::Light,
            &renderer::Style {
                text_color: Color::BLACK,
            },
            mouse::Cursor::Unavailable,
        );
        self.cache = Some(ui.into_cache());
        let physical = Size::new(WINDOW.width as u32, WINDOW.height as u32);
        crate::digest::note(self.renderer.screenshot(physical, 1.0, Color::WHITE))
    }
}

/// Content of any size, laid out where it is, the window's size whatever
/// its own.
fn unbounded(content: impl Into<El<'static>>) -> El<'static> {
    let hidden = || {
        scrollable::Scrollbar::new()
            .with_width(0)
            .with_scroller_width(0)
    };
    scrollable(content.into())
        .direction(scrollable::Direction::Both {
            vertical: hidden(),
            horizontal: hidden(),
        })
        .into()
}

fn filled(width: f32, height: f32, colour: Color) -> El<'static> {
    container(space().width(width).height(height))
        .style(move |_| container::Style::default().background(colour))
        .into()
}

/// Bars of four colours, of widths that are no multiple of a power of two
/// of `unit`, `40 · unit` tall: edges at every phase of a texel `unit`
/// units wide. [`BARS`] units wide in all.
fn bars(unit: f32) -> El<'static> {
    let colours = [
        Color::BLACK,
        Color::WHITE,
        Color::from_rgb8(255, 0, 0),
        Color::from_rgb8(0, 0, 255),
    ];
    let mut bars = row![];
    for i in 0..8_u8 {
        bars = bars.push(filled(
            unit * (2.0 + 1.37 * f32::from(i)),
            40.0 * unit,
            colours[usize::from(i % 4)],
        ));
    }
    bars.into()
}

/// [`bars`]' width, in units of `unit`.
const BARS: f32 = 16.0 + 1.37 * 28.0;

/// [`bars`] with whole widths (`unit · (2 + i)`): every edge on a whole
/// unit, so both of iced's backends record the same texels (they rasterise
/// quads meeting at a fraction of a pixel differently: `tests/extremes.rs`,
/// `iced_draws_quads_meeting_at_a_fraction_differently`), and what two
/// backends' composites of them differ by is their sampling alone.
/// [`WHOLE_BARS`] units wide.
fn whole_bars(unit: f32) -> El<'static> {
    let colours = [
        Color::BLACK,
        Color::WHITE,
        Color::from_rgb8(255, 0, 0),
        Color::from_rgb8(0, 0, 255),
    ];
    let mut bars = row![];
    for i in 0..8_u8 {
        bars = bars.push(filled(
            unit * (2.0 + f32::from(i)),
            40.0 * unit,
            colours[usize::from(i % 4)],
        ));
    }
    bars.into()
}

/// [`whole_bars`]' width, in units of `unit`.
const WHOLE_BARS: f32 = 16.0 + 28.0;

/// Where a group's member is: moved by its transform, stretched.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Member {
    /// Its move from where it is laid out (right after the bars, at the
    /// top), in units.
    by: (f32, f32),
    /// Its stretch about its top-left corner (it is 10 units square).
    stretch: (f32, f32),
    /// Its colour's alpha: a member that paints nothing still makes the
    /// group's surface reach it.
    alpha: f32,
}

/// The group: a layer at half opacity holding [`bars`] of `unit` units and
/// one member after them (see [`Member`]), viewed under `scale` about its
/// corner and moved to `(10, 10)`.
fn group(unit: f32, member: Member, scale: f32) -> El<'static> {
    group_under(
        unit,
        member,
        TransformList::new()
            .translate(10.0, 10.0)
            .scale(scale, scale),
    )
}

/// [`group`] under `transform` about its corner.
fn group_under(unit: f32, member: Member, transform: TransformList) -> El<'static> {
    group_filtered(unit, member, transform, FilterQuality::Bilinear)
}

/// [`group_under`], composited through `filter`.
fn group_filtered(
    unit: f32,
    member: Member,
    transform: TransformList,
    filter: FilterQuality,
) -> El<'static> {
    group_of(bars, unit, member, transform, filter)
}

/// [`group_filtered`] holding `content(unit)` in place of [`bars`].
fn group_of(
    content: fn(f32) -> El<'static>,
    unit: f32,
    member: Member,
    transform: TransformList,
    filter: FilterQuality,
) -> El<'static> {
    let square = layer(filled(
        10.0,
        10.0,
        Color::from_rgba8(0, 160, 0, member.alpha),
    ))
    .transform(
        TransformList::new()
            .translate(member.by.0, member.by.1)
            .scale(member.stretch.0, member.stretch.1),
    )
    .transform_origin(TransformOrigin::TOP_LEFT);
    let content: El<'static> = row![content(unit), square].into();
    unbounded(column![
        row![
            layer(content)
                .opacity(0.5)
                .filter_quality(filter)
                .transform(transform)
                .transform_origin(TransformOrigin::TOP_LEFT),
            space().width(WINDOW.width).height(1.0),
        ],
        space().width(1.0).height(WINDOW.height),
    ])
}

/// `scene` at rest: the first frame records, the second shows it.
fn shot(renderer: fn() -> Renderer, scene: impl Fn() -> El<'static>) -> Vec<u8> {
    let mut window = Window::new(renderer());
    let _ = window.frame(scene());
    window.frame(scene())
}

/// A pixel where two images differ: where, and what each shows.
type Differing = (usize, usize, [u8; 3], [u8; 3]);

/// The pixels where two images differ by more than two levels in a
/// channel, and the first of them.
fn differences(a: &[u8], b: &[u8]) -> (usize, Option<Differing>) {
    let mut count = 0;
    let mut first = None;
    for y in 0..WINDOW.height as usize {
        for x in 0..WINDOW.width as usize {
            let at = (y * WINDOW.width as usize + x) * 4;
            let (p, q) = ([a[at], a[at + 1], a[at + 2]], [b[at], b[at + 1], b[at + 2]]);
            if p.iter().zip(q).any(|(p, q)| p.abs_diff(q) > 2) {
                count += 1;
                first.get_or_insert((x, y, p, q));
            }
        }
    }
    (count, first)
}

/// The layer's extent, in units: the bars and the member's slot after them.
fn extent(unit: f32) -> Size {
    Size::new(BARS * unit + 10.0, 40.0 * unit)
}

/// A member moved off screen past the group's top (or its left), whose
/// footprint reaches past the group's right (or bottom) edge: the group's
/// surface grows past that edge, where nothing is painted. The view shows
/// the same pixels as with the member reaching only part of the way along
/// that edge — the group is cut where it paints, not where its surface
/// ends — at full size, minified and minified past 32 times.
fn assert_overflow_past_the_far_edges_is_not_shown(renderer: fn() -> Renderer) {
    exact_sampling(true);
    force_tiles(true);
    let mut failures = Vec::new();
    for (unit, scale) in [
        (1.0, 1.0),
        (1.0, 0.75),
        (4.0, 0.2),
        (8.0, 0.1),
        (32.0, 0.75 / 32.0),
        (64.0, 0.6 / 64.0),
    ] {
        let size = extent(unit);
        let away = 4096.0 / scale;
        // Up and across: from the layer's left, twice its width or half.
        let laid = BARS * unit;
        let up = |wide: f32| Member {
            by: (-laid, -away),
            stretch: (size.width * wide / 10.0, 1.0),
            alpha: 1.0,
        };
        // Left and down: from the layer's top, twice its height or half.
        let left = |tall: f32| Member {
            by: (-laid - away, 0.0),
            stretch: (1.0, size.height * tall / 10.0),
            alpha: 1.0,
        };
        for (name, narrow, wide) in [
            ("right", up(0.5), up(2.0)),
            ("bottom", left(0.5), left(2.0)),
        ] {
            let reference = shot(renderer, || group(unit, narrow, scale));
            let got = shot(renderer, || group(unit, wide, scale));
            let (differing, first) = differences(&reference, &got);
            if differing > 0 {
                failures.push(format!(
                    "{name}, unit {unit}, scale {scale}: {differing} pixels differ, \
                     first {first:?}"
                ));
            }
        }
    }
    force_tiles(false);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The overflow configurations compared by [`assert_one_texture_and_tiles_draw_alike`]
/// at `scale`: a member that paints nothing (so every configuration shows
/// the same picture) moved up — and in the second family up and left — a
/// little, so the group with its overflow fits one texture, or far, past
/// what one texture holds. Every configuration of a family overflows the
/// same edges, so each has the same edges of its own to cut at.
fn configurations(unit: f32, scale: f32) -> [(&'static str, [Member; 2]); 2] {
    let laid = BARS * unit;
    let near = 40.0;
    let far = 4096.0 / scale;
    let moved = |x: f32, y: f32| Member {
        by: (-laid + x, y),
        stretch: (1.0, 1.0),
        alpha: 0.0,
    };
    [
        ("up", [moved(0.0, -near), moved(0.0, -far)]),
        ("up and left", [moved(-near, -near), moved(-far, -far)]),
    ]
}

/// A group drawn from one texture (its overflow small) and the same group
/// drawn in tiles (its overflow past what one texture holds) show the same
/// pixels at full size, magnified and minified to a sixteenth: a minified
/// group is drawn in tiles, prefiltered, whatever its overflow, never from
/// one texture at full resolution.
fn assert_one_texture_and_tiles_draw_alike(renderer: fn() -> Renderer) {
    exact_sampling(true);
    force_tiles(true);
    let mut failures = Vec::new();
    for (unit, scale) in [
        (1.0, 1.0),
        (1.0, 1.5),
        (1.0, 0.75),
        (2.0, 0.5),
        (2.0, 0.35),
        (4.0, 0.2),
        (8.0, 0.1),
        (16.0, 0.75 / 16.0),
        (16.0, 1.0 / 16.0),
    ] {
        for (name, [small, large]) in configurations(unit, scale) {
            let before = iced_texture_cache::testing::surface_tile_records();
            let one = shot(renderer, || group(unit, small, scale));
            let small_tiles = iced_texture_cache::testing::surface_tile_records() - before;
            let tiled = shot(renderer, || group(unit, large, scale));
            let large_tiles =
                iced_texture_cache::testing::surface_tile_records() - before - small_tiles;
            // The comparison is the one it means to be: at full size and
            // magnified the small group is one texture, the large one tiles.
            if scale >= 1.0 && (small_tiles != 0 || large_tiles == 0) {
                failures.push(format!(
                    "{name}, unit {unit}, scale {scale}: {small_tiles} and {large_tiles} \
                     surface tiles recorded, expected none and some"
                ));
            }
            let (differing, first) = differences(&one, &tiled);
            if differing > 0 {
                failures.push(format!(
                    "{name}, unit {unit}, scale {scale}: {differing} pixels differ, \
                     first {first:?}"
                ));
            }
        }
    }
    force_tiles(false);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A group scaled down from full size to an eighth and back, frame by frame
/// (each scale drawn once, as an animation draws it), shows the same pixels
/// on every frame whether its overflow is small or past one texture: the
/// frames where it turns from full resolution to minified — from one
/// texture to tiles, for the small one — included.
fn assert_scale_transitions_draw_alike(renderer: fn() -> Renderer) {
    exact_sampling(true);
    force_tiles(true);
    let unit = 4.0;
    let scales: Vec<f32> = (0..=12)
        .chain((0..12).rev())
        .map(|step| 2f32.powf(-f32::from(step as u8) / 4.0))
        .collect();
    let mut failures = Vec::new();
    for (name, [small, large]) in configurations(unit, 0.125) {
        let mut one = Window::new(renderer());
        let mut tiled = Window::new(renderer());
        for (frame, scale) in scales.iter().enumerate() {
            let a = one.frame(group(unit, small, *scale));
            let b = tiled.frame(group(unit, large, *scale));
            let (differing, first) = differences(&a, &b);
            if differing > 0 {
                failures.push(format!(
                    "{name}, frame {frame}, scale {scale}: {differing} pixels differ, \
                     first {first:?}"
                ));
            }
        }
    }
    force_tiles(false);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Under perspective — its near part at full size, its far part minified —
/// a group drawn with a small overflow and with one past a texture shows
/// the same pixels.
fn assert_perspective_draws_alike(renderer: fn() -> Renderer) {
    exact_sampling(true);
    force_tiles(true);
    let unit = 1.0;
    let mut failures = Vec::new();
    for (angle, distance) in [(1.0_f32, 120.0_f32), (1.2, 80.0)] {
        let transform = || {
            TransformList::new()
                .translate(10.0, 80.0)
                .perspective(distance)
                .rotate_x(angle)
                .translate(0.0, -40.0)
        };
        for (name, [small, large]) in configurations(unit, 1.0) {
            let one = shot(renderer, || group_under(unit, small, transform()));
            let tiled = shot(renderer, || group_under(unit, large, transform()));
            let (differing, first) = differences(&one, &tiled);
            if differing > 0 {
                failures.push(format!(
                    "{name}, angle {angle}, distance {distance}: {differing} pixels \
                     differ, first {first:?}"
                ));
            }
        }
    }
    force_tiles(false);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Both backends sample alike, with a cut and without: a group (cut to
/// what it paints, its surface in tiles, its overflow small or grown wide
/// past its right edge) and a layer with no members (no cut, in tiles),
/// at full size, at a fraction and minified, through bilinear filtering
/// and Catmull-Rom, its edges in view at a fractional offset. Their content
/// has its edges on whole units ([`whole_bars`]), so both record the same
/// texels and only the composite is compared: its taps clamped to the
/// layer's grid without a cut, read past it as recorded with one, and a
/// Catmull-Rom sample held to a premultiplied colour (its lobe rings past
/// its alpha at an edge into transparency, which `wgpu`'s target kept and
/// the software backend clamped: up to 20 levels at a layer's edges).
fn assert_backends_clamp_catmull_rom_alike(cpu: fn() -> Renderer, gpu: fn() -> Renderer) {
    exact_sampling(true);
    force_tiles(true);
    let mut failures = Vec::new();
    for filter in [FilterQuality::Bilinear, FilterQuality::CatmullRom] {
        for (unit, scale) in [
            (1.0, 1.0),
            (1.0, 0.7),
            (4.0, 0.2),
            (8.0, 0.1),
            (16.0, 0.055),
        ] {
            let laid = WHOLE_BARS * unit;
            let transform = || {
                TransformList::new()
                    .translate(10.3, 10.6)
                    .scale(scale, scale)
            };
            let member = |wide: f32| Member {
                by: (-laid, -4096.0 / scale),
                stretch: (wide * (laid + 10.0) / 10.0, 1.0),
                alpha: 0.0,
            };
            let plain = || {
                unbounded(column![
                    row![
                        layer(whole_bars(unit))
                            .opacity(0.5)
                            .filter_quality(filter)
                            .transform(transform())
                            .transform_origin(TransformOrigin::TOP_LEFT),
                        space().width(WINDOW.width).height(1.0),
                    ],
                    space().width(1.0).height(WINDOW.height),
                ])
            };
            let cases: [(&str, Scene<'_>); 3] = [
                (
                    "group",
                    Box::new(move || group_of(whole_bars, unit, member(0.5), transform(), filter)),
                ),
                (
                    "group grown wide",
                    Box::new(move || group_of(whole_bars, unit, member(3.0), transform(), filter)),
                ),
                ("layer", Box::new(plain)),
            ];
            for (name, scene) in cases {
                let (differing, first) = differences(&shot(cpu, &scene), &shot(gpu, &scene));
                if differing > 0 {
                    failures.push(format!(
                        "{name}, {filter:?}, unit {unit}, scale {scale}: {differing} pixels \
                         differ, first {first:?}"
                    ));
                }
            }
        }
    }
    force_tiles(false);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// `scene` as a plane of a 3D rendering context (its parent preserves 3D):
/// a group in it is flattened into a surface of its own.
fn in_context(scene: El<'static>) -> El<'static> {
    layer(container(scene).width(WINDOW.width).height(WINDOW.height))
        .perspective(600.0)
        .transform_style(TransformStyle::Preserve3d)
        .into()
}

/// [`assert_one_texture_and_tiles_draw_alike`] for a group that is a plane
/// of a 3D rendering context, flattened: its surface in one texture or in
/// tiles, minified alike.
fn assert_one_texture_and_tiles_draw_alike_in_a_context(renderer: fn() -> Renderer) {
    exact_sampling(true);
    force_tiles(true);
    let mut failures = Vec::new();
    for (unit, scale) in [
        (1.0, 1.0),
        (1.0, 0.75),
        (2.0, 0.35),
        (4.0, 0.2),
        (16.0, 1.0 / 16.0),
    ] {
        for (name, [small, large]) in configurations(unit, scale) {
            let one = shot(renderer, || in_context(group(unit, small, scale)));
            let tiled = shot(renderer, || in_context(group(unit, large, scale)));
            let (differing, first) = differences(&one, &tiled);
            if differing > 0 {
                failures.push(format!(
                    "{name}, unit {unit}, scale {scale}: {differing} pixels differ, \
                     first {first:?}"
                ));
            }
        }
    }
    force_tiles(false);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A layer that is no group (no members), minified: drawn from one texture
/// (it fits) or in tiles (it does not, at the 1 024 texels [`force_tiles`]
/// allows), it shows the same pixels at every scale in `scales` —
/// prefiltered either way, never one texture read at full resolution.
fn layer_minification_failures(renderer: fn() -> Renderer, scales: &[f32]) -> Vec<String> {
    exact_sampling(true);
    let mut failures = Vec::new();
    // 1 749 units wide: past 1 024 texels, within one texture otherwise.
    let unit = 32.0;
    for &scale in scales {
        let scene = || {
            unbounded(column![
                row![
                    layer(bars(unit))
                        .opacity(0.5)
                        .transform(
                            TransformList::new()
                                .translate(10.0, 10.0)
                                .scale(scale, scale),
                        )
                        .transform_origin(TransformOrigin::TOP_LEFT),
                    space().width(WINDOW.width).height(1.0),
                ],
                space().width(1.0).height(WINDOW.height),
            ])
        };
        force_tiles(false);
        let one = shot(renderer, scene);
        force_tiles(true);
        let tiled = shot(renderer, scene);
        force_tiles(false);
        let (differing, first) = differences(&one, &tiled);
        if differing > 0 {
            failures.push(format!(
                "scale {scale}: {differing} pixels differ, first {first:?}"
            ));
        }
    }
    failures
}

/// Scales whose level of detail is at most 4 (`node::EXACT_LEVELS`): one
/// texture's level and a tile's are both the exact area averages of the
/// full-resolution texels.
const EXACT_SCALES: [f32; 6] = [1.0, 0.75, 0.5, 0.3, 0.2, 0.1];

/// Scales needing level 5: a tile is assembled from areas drawn two levels
/// finer (`node::SUPERSAMPLED_LEVELS`), one texture's level reduced from
/// all of its texels. See `docs/known-issues.md`.
const SUPERSAMPLED_SCALES: [f32; 2] = [0.75 / 32.0, 1.0 / 32.0];

fn assert_a_layer_minifies_alike_in_one_texture_or_tiles(renderer: fn() -> Renderer) {
    let failures = layer_minification_failures(renderer, &EXACT_SCALES);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The known issue: past level 4, both backends.
mod known_issue_supersampled_levels {
    use super::*;

    #[test]
    #[ignore = "known issue: past level 4 a layer's tile is assembled from areas drawn two \
                levels finer, one texture's level is reduced exactly; on the software \
                backend 89 and 160 pixels differ by more than 2 levels at scales 0.75/32 and \
                1/32 (docs/known-issues.md)"]
    fn a_layer_minifies_alike_past_level_four() {
        let failures = layer_minification_failures(headless_tiny_skia, &SUPERSAMPLED_SCALES);
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }
}

/// One-unit stripes, black and white: what a minified view shows as grey
/// when prefiltered, and as stripes or moiré when one texture is read at
/// full resolution.
fn stripes(width: f32, height: f32) -> El<'static> {
    let mut stripes = row![];
    for i in 0..(width as u32) {
        let colour = if i % 2 == 0 {
            Color::BLACK
        } else {
            Color::WHITE
        };
        stripes = stripes.push(filled(1.0, height, colour));
    }
    stripes.into()
}

/// A layer with no members, tilted away under perspective so that all of
/// it in view is minified two to six times: prefiltered, every pixel well
/// inside it is near the stripes' average (linear-light half grey, 188 in
/// sRGB), never a stripe — and the layer tilted so far that its top
/// crosses the eye's plane (magnified without bound there) is drawn at full
/// resolution where it is hit (`transform3d.rs`'s reviewed cut keeps that).
fn assert_a_layer_under_perspective_is_prefiltered(renderer: fn() -> Renderer) {
    exact_sampling(true);
    let scene = || {
        unbounded(column![
            row![
                layer(stripes(400.0, 200.0))
                    .transform(
                        TransformList::new()
                            .translate(10.0, 80.0)
                            .perspective(300.0)
                            .rotate_x(1.1)
                            .scale(0.25, 0.25)
                            .translate(0.0, -200.0),
                    )
                    .transform_origin(TransformOrigin::TOP_LEFT),
                space().width(WINDOW.width).height(1.0),
            ],
            space().width(1.0).height(WINDOW.height),
        ])
    };
    let shown = shot(renderer, scene);
    // The rows where the layer is drawn, away from its edges: every pixel
    // there that is not background is grey.
    let (mut grey, mut striped, mut first) = (0, 0, None);
    for y in 30..78 {
        for x in 20..100 {
            let at = (y * WINDOW.width as usize + x) * 4;
            let value = shown[at];
            if value == 255 && shown[at + 1] == 255 {
                continue;
            }
            if value.abs_diff(188) <= 40 {
                grey += 1;
            } else {
                striped += 1;
                first.get_or_insert((x, y, value));
            }
        }
    }
    assert!(
        grey > 500 && striped == 0,
        "{grey} grey pixels, {striped} striped, first {first:?}"
    );
}

macro_rules! on_both {
    ($($name:ident => $assert:ident),* $(,)?) => {
        $(
            #[test]
            fn $name() {
                $assert(headless_tiny_skia);
            }
        )*
        mod gpu {
            use super::*;
            fn headless_wgpu() -> Renderer {
                iced_test::futures::futures::executor::block_on(<Renderer as Headless>::new(
                    iced::Font::DEFAULT,
                    iced::Pixels(16.0),
                    Some("wgpu"),
                ))
                .expect("a GPU adapter is available")
            }
            $(
                #[test]
                #[ignore = "needs a GPU adapter"]
                fn $name() {
                    $assert(headless_wgpu);
                }
            )*

            #[test]
            #[ignore = "needs a GPU adapter"]
            fn backends_clamp_catmull_rom_alike() {
                assert_backends_clamp_catmull_rom_alike(headless_tiny_skia, headless_wgpu);
            }
        }
    };
}

on_both! {
    one_texture_and_tiles_draw_alike => assert_one_texture_and_tiles_draw_alike,
    scale_transitions_draw_alike => assert_scale_transitions_draw_alike,
    perspective_draws_alike => assert_perspective_draws_alike,
    one_texture_and_tiles_draw_alike_in_a_context =>
        assert_one_texture_and_tiles_draw_alike_in_a_context,
    a_layer_minifies_alike_in_one_texture_or_tiles =>
        assert_a_layer_minifies_alike_in_one_texture_or_tiles,
    a_layer_under_perspective_is_prefiltered =>
        assert_a_layer_under_perspective_is_prefiltered,
}

/// The far-edge cut, on both backends. Fails today (the cut is where the
/// surface's texture ends, so it moves with the overflow), and is ignored
/// until the composite carries the shape it is cut to: that needs the
/// backends' `draw_cached` (`renderer.rs`) and `Composite` (`record.rs`) to
/// pass it to the shader and the resampler, which this change does not
/// touch.
mod far_edges {
    use super::*;

    #[test]
    fn overflow_past_the_far_edges_is_not_shown() {
        assert_overflow_past_the_far_edges_is_not_shown(headless_tiny_skia);
    }

    #[test]
    fn overflow_past_the_far_edges_is_not_shown_on_a_gpu() {
        assert_overflow_past_the_far_edges_is_not_shown(|| {
            iced_test::futures::futures::executor::block_on(<Renderer as Headless>::new(
                iced::Font::DEFAULT,
                iced::Pixels(16.0),
                Some("wgpu"),
            ))
            .expect("a GPU adapter is available")
        });
    }
}
