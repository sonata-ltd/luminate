//! Content far from what is in view never changes what is in view: a layer
//! whose content reaches billions of units past a small on-screen part
//! shows that part exactly as it shows without the far content — at the
//! resolution it asks for, not one lowered to fit the whole extent in a
//! tile grid.
//!
//! Uses the test hooks, which act on the test's thread only (see
//! `testing`), so the tests run in parallel. Every assertion runs on both
//! backends.
#![cfg(all(feature = "tiny-skia", feature = "canvas"))]

use std::time::Duration;

use iced::advanced::Renderer as _;
use iced::advanced::clipboard;
use iced::advanced::renderer::{self, Headless};
use iced::time::Instant;
use iced::widget::scrollable;
use iced::widget::{column, container, row, space};
use iced::{Color, Event, Rectangle, Size, mouse, window};
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::iced_animate::gradient::{
    CircleSize, Gradient, GradientMix, LineOffset, Position, RadialShape, Side,
};
use iced_texture_cache::iced_animate::values::LengthPercentage;
use iced_texture_cache::testing::{force_tiles, headless_tiny_skia, surface_tile_records};
use iced_texture_cache::transform::{TransformList, TransformOrigin};
use iced_texture_cache::{Renderer, gradient, layer};
use luminate_testkit::rng::SplitMix;

const WINDOW: Size = Size::new(120.0, 90.0);

type El<'a> = iced_texture_cache::Element<'a, ()>;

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
    let hidden = || scrollable::Scrollbar::new().width(0).scroller_width(0);
    scrollable(content.into())
        .direction(scrollable::Direction::Both {
            vertical: hidden(),
            horizontal: hidden(),
        })
        .into()
}

/// A one-pixel checkerboard, black and white.
#[derive(Debug, Clone, Copy)]
struct Checks;

impl<Message> iced::widget::canvas::Program<Message, iced::Theme, Renderer> for Checks {
    type State = ();

    fn draw(
        &self,
        _state: &(),
        renderer: &Renderer,
        _theme: &iced::Theme,
        bounds: Rectangle,
        _cursor: iced::mouse::Cursor,
    ) -> Vec<iced::widget::canvas::Geometry<Renderer>> {
        let mut frame = iced::widget::canvas::Frame::new(renderer, bounds.size());
        frame.fill_rectangle(iced::Point::ORIGIN, bounds.size(), Color::WHITE);
        for y in 0..bounds.height as u32 {
            for x in (y % 2..bounds.width as u32).step_by(2) {
                frame.fill_rectangle(
                    iced::Point::new(x as f32, y as f32),
                    Size::new(1.0, 1.0),
                    Color::BLACK,
                );
            }
        }
        vec![frame.into_geometry()]
    }
}

fn checks() -> El<'static> {
    iced::widget::canvas(Checks)
        .width(100.0)
        .height(40.0)
        .into()
}

/// What lies far from the checkerboard, in the same layer.
#[derive(Debug, Clone, Copy)]
struct Far {
    /// How far past the checkerboard it reaches: across, down.
    reach: (f32, f32),
    /// What is there.
    end: End,
}

/// What sits at the far end.
#[derive(Debug, Clone, Copy, PartialEq)]
enum End {
    /// Nothing: empty space all the way.
    Empty,
    /// A red square.
    Solid,
    /// A red square that is a layer of its own, a member of the layer
    /// around, which is a group (half opacity): its surface reaches it.
    Member,
    /// A red square that is a member laid out next to the checkerboard and
    /// moved `reach` away by its transform: the group's surface grows to
    /// hold it (overflow), the layer's layout does not. Scaled up with its
    /// reach (ten units at most a hundred thousand away), so that `f32`
    /// still holds it there: a square narrower than `f32`'s spacing where
    /// it lands has no extent, and no overflow to grow to.
    Flung,
}

fn red_square() -> El<'static> {
    container(space().width(10.0).height(10.0))
        .style(|_| container::Style::default().background(Color::from_rgb8(255, 0, 0)))
        .into()
}

/// The far content: `reach` of empty space and what sits at its end.
fn far_content(far: Far) -> El<'static> {
    let (across, down) = far.reach;
    let end = || -> El<'static> {
        match far.end {
            End::Empty => space().width(0.0).height(0.0).into(),
            End::Solid => red_square(),
            End::Member => layer(red_square()).into(),
            End::Flung => unreachable!("laid out near"),
        }
    };
    if far.end == End::Flung {
        let size = (across.max(down) / 1e5).max(1.0);
        return layer(red_square())
            .transform(
                TransformList::new()
                    .translate(across, down)
                    .scale(size, size),
            )
            .transform_origin(TransformOrigin::TOP_LEFT)
            .into();
    }
    if down == 0.0 {
        row![space().width(across).height(1.0), end()].into()
    } else if across == 0.0 {
        column![space().width(1.0).height(down), end()].into()
    } else {
        column![
            space().width(1.0).height(down),
            row![space().width(across).height(1.0), end()]
        ]
        .into()
    }
}

/// A layer holding the checkerboard `lead` units in from its corner and
/// `far` content past it (none: the checkerboard alone), viewed under
/// `scale` about its corner and moved to `(10, 10)`.
fn scene(lead: f32, far: Option<Far>, scale: f32) -> El<'static> {
    let board: El<'static> = row![space().width(lead).height(1.0), checks()].into();
    let content: El<'static> = match far {
        Some(far) if far.reach.1 == 0.0 || far.end == End::Flung => {
            row![board, far_content(far)].into()
        }
        Some(far) => column![board, far_content(far)].into(),
        None => board,
    };
    let group = far.is_some_and(|far| matches!(far.end, End::Member | End::Flung));
    // With a window's length of space after it each way, so that the
    // scrollable's content covers the window wherever the transform moves
    // the layer (its own layout is untouched).
    unbounded(column![
        row![
            layer(content)
                .opacity(if group { 0.5 } else { 1.0 })
                .transform(
                    TransformList::new()
                        .translate(10.0 - lead * scale, 10.0)
                        .scale(scale, scale),
                )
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

/// Path equality up to one store's rounding ([`ROUNDING`]): every pixel
/// past it, and the first of them.
///
/// [`ROUNDING`]: luminate_testkit::tolerance::ROUNDING
fn differences(a: &[u8], b: &[u8]) -> (usize, Option<Differing>) {
    let mut count = 0;
    let mut first = None;
    for y in 0..WINDOW.height as usize {
        for x in 0..WINDOW.width as usize {
            let at = (y * WINDOW.width as usize + x) * 4;
            let (p, q) = ([a[at], a[at + 1], a[at + 2]], [b[at], b[at + 1], b[at + 2]]);
            if !luminate_testkit::tolerance::ROUNDING.holds_px(&a[at..at + 4], &b[at..at + 4]) {
                count += 1;
                first.get_or_insert((x, y, p, q));
            }
        }
    }
    (count, first)
}

/// The reviewer's case: a 1e10-wide spacer after a small on-screen
/// checkerboard, in the same layer, near the origin where layout precision
/// is ample. The checkerboard shows as it does alone, every pixel black or
/// white as it should be.
fn assert_a_far_spacer_leaves_the_view_alone(renderer: fn() -> Renderer) {
    let far = Far {
        reach: (1e10, 0.0),
        end: End::Empty,
    };
    let alone = shot(renderer, || scene(0.0, None, 1.0));
    let spaced = shot(renderer, || scene(0.0, Some(far), 1.0));
    let mut wrong = 0;
    for y in 10..50 {
        for x in 10..110 {
            let black = (x - 10 + y - 10) % 2 == 0;
            let want = if black { [0, 0, 0] } else { [255, 255, 255] };
            let at = (y * WINDOW.width as usize + x) * 4;
            let got = [spaced[at], spaced[at + 1], spaced[at + 2]];
            // A checker square's interior against its colour.
            wrong +=
                usize::from(!luminate_testkit::tolerance::GPU_VS_REFERENCE.holds_px(&got, &want));
        }
    }
    let (differing, first) = differences(&alone, &spaced);
    assert!(
        wrong == 0 && differing == 0,
        "{wrong} checked pixels wrong; {differing} pixels differ from the view \
         without the spacer, first {first:?}"
    );
}

/// A group whose member overflows it off screen to the left and up, by an
/// odd number of units, shows its minified on-screen part exactly as with
/// the member overflowing downwards instead: the surface's coarse texels
/// pair the same units of what is in view wherever its overflow starts.
fn assert_overflow_on_the_left_keeps_coarse_texels_in_phase(renderer: fn() -> Renderer) {
    force_tiles(true);
    let grouped = |x: f32, y: f32| {
        let member = layer(red_square())
            .transform(TransformList::new().translate(x, y).scale(9.0, 9.0))
            .transform_origin(TransformOrigin::TOP_LEFT);
        let content: El<'static> = row![space().width(19.0).height(1.0), checks(), member].into();
        unbounded(column![
            row![
                layer(content)
                    .opacity(0.5)
                    .transform(TransformList::new().translate(0.5, 10.0).scale(0.5, 0.5))
                    .transform_origin(TransformOrigin::TOP_LEFT),
                space().width(WINDOW.width).height(1.0),
            ],
            space().width(1.0).height(WINDOW.height),
        ])
    };
    let down = shot(renderer, || grouped(-60.0, 2001.0));
    let left = shot(renderer, || grouped(-2001.0, -1501.0));
    force_tiles(false);
    let (differing, first) = differences(&down, &left);
    assert_eq!(differing, 0, "first {first:?}");
}

/// A small deterministic generator (testkit `SplitMix`): the cases are the same on
/// every run and both backends.
struct Cases(SplitMix);

impl Cases {
    fn next(&mut self) -> u64 {
        self.0.next_u64()
    }

    /// Uniform in `[0, 1)`.
    fn unit(&mut self) -> f64 {
        self.0.unit()
    }

    /// Log-uniform in `[low, high)`.
    fn log(&mut self, low: f64, high: f64) -> f64 {
        (low.ln() + self.unit() * (high.ln() - low.ln())).exp()
    }
}

/// Adding far content — of any reach from a thousand units to `f32::MAX`'s
/// neighbourhood, across, down or both, empty, something at its end, a
/// member laid out there or a member moved there by its transform — to a
/// layer never changes the pixels of its on-screen part: the view is the
/// same as with the same content a short way off (tiled alike, within one
/// grid), at full size, magnified and minified — and minified past 32
/// times, with a member off screen to the left or up by any amount, the
/// same as with it just off screen there ([`minified_failures`]).
fn assert_far_content_never_changes_the_view(renderer: fn() -> Renderer) {
    // Tiles past 1 024 texels on both backends alike, so the reference
    // with a short spacer is tiled as the far ones are.
    force_tiles(true);
    let mut cases = Cases(SplitMix(0x5eed_f00d));
    let mut failures = Vec::new();
    for case in 0..32 {
        // Half just past one grid (`2^24` texels: from ten thousand units
        // to ten billion), half anywhere up to `f32::MAX`'s neighbourhood.
        let reach = if case % 2 == 0 {
            cases.log(1e4, 1e10)
        } else {
            cases.log(1e3, 3e38)
        } as f32;
        let direction = cases.next() % 3;
        let end = [End::Empty, End::Solid, End::Member, End::Flung][(cases.next() % 4) as usize];
        let lead = (cases.next() % 64) as f32;
        let scale = [1.0, 2.0, 0.5, 1.5][(cases.next() % 4) as usize];
        let shape = |reach: f32| match direction {
            0 => (reach, 0.0),
            1 => (0.0, reach),
            _ => (reach, reach),
        };
        let near = Far {
            reach: shape(2000.0),
            end,
        };
        let far = Far {
            reach: shape(reach),
            end,
        };
        let reference = shot(renderer, || scene(lead, Some(near), scale));
        let got = shot(renderer, || scene(lead, Some(far), scale));
        let (differing, first) = differences(&reference, &got);
        if differing > 0 {
            failures.push(format!(
                "case {case}: {far:?}, lead {lead}, scale {scale}: {differing} pixels \
                 differ, first {first:?}"
            ));
        }
    }
    failures.extend(minified_failures(renderer));
    force_tiles(false);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Bars of four colours, of widths that are no multiple of a power of two
/// of `unit`, `40 · unit` tall: edges at every phase of a texel `unit`
/// units wide.
fn bars(unit: f32) -> El<'static> {
    let colours = [
        Color::BLACK,
        Color::WHITE,
        Color::from_rgb8(255, 0, 0),
        Color::from_rgb8(0, 0, 255),
    ];
    let mut bars = row![];
    for i in 0..8_u8 {
        let colour = colours[usize::from(i % 4)];
        bars = bars.push(
            container(
                space()
                    .width(unit * (2.0 + 1.37 * f32::from(i)))
                    .height(40.0 * unit),
            )
            .style(move |_| container::Style::default().background(colour)),
        );
    }
    bars.into()
}

/// A group (half opacity) holding [`bars`] of `unit` units `lead` units in
/// from its corner (then empty space `1024 · unit` long) and a red square,
/// a member laid out after them and
/// moved `(across, down)` by its transform, viewed under `scale` about its
/// corner and moved to `(10, 10)`. Moved far along an axis, the square is
/// scaled up along that axis only (as [`End::Flung`] is, so that `f32`
/// still holds it there): along the other it stays within the layer, and
/// the group's surface grows only where it is moved.
fn minified_scene(unit: f32, lead: f32, (across, down): (f32, f32), scale: f32) -> El<'static> {
    let stretch = |by: f32| (by.abs() / 1e5).max(1.0);
    let member = layer(red_square())
        .transform(
            TransformList::new()
                .translate(across, down)
                .scale(stretch(across), stretch(down)),
        )
        .transform_origin(TransformOrigin::TOP_LEFT);
    // A spacer as long as `unit` tiles after them: the layer's own grid,
    // and so its group surface's, has the levels down to `unit` texels.
    let content: El<'static> = row![
        space().width(lead).height(1.0),
        bars(unit),
        member,
        space().width(1024.0 * unit).height(1.0)
    ]
    .into();
    unbounded(column![
        row![
            layer(content)
                .opacity(0.5)
                .transform(
                    TransformList::new()
                        .translate(10.0 - lead * scale, 10.0)
                        .scale(scale, scale),
                )
                .transform_origin(TransformOrigin::TOP_LEFT),
            space().width(WINDOW.width).height(1.0),
        ],
        space().width(1.0).height(WINDOW.height),
    ])
}

/// The minified half of [`assert_far_content_never_changes_the_view`]'s
/// property, its failures. Minified past 32 times (pyramid levels 5 to 13),
/// a group whose member is moved off screen to the left, up or both — by
/// any amount, up to `f32::MAX`'s neighbourhood — shows its view exactly as
/// with the member moved just off screen the same way: its surface starts
/// that far out, and every level's texels still pair the same units of what
/// is in view, at the level the view needs whatever the surface's extent.
fn minified_failures(renderer: fn() -> Renderer) -> Vec<String> {
    let mut cases = Cases(SplitMix(0x1eff_7a11));
    let mut failures = Vec::new();
    for case in 0..24 {
        // Level 14 is out of reach at a scale factor of 1: a map whose
        // determinant is below `1e-8` (a scale below `1e-4`) hides the
        // layer, by design; level 13 only at a scale of `2^-13`.
        let level = 5 + case % 9;
        let unit = 2f32.powi(level);
        let fraction = [1.0, 0.75, 0.6][(cases.next() % 3) as usize];
        let scale = if level == 13 { 1.0 } else { fraction } / unit;
        // Off screen: past twice the window's width in device pixels.
        let least = 256.0 / f64::from(scale);
        let reach = if case % 2 == 0 {
            cases.log(least, least * 1e4)
        } else {
            cases.log(least, 3e38)
        } as f32;
        let direction = cases.next() % 3;
        let lead = (cases.unit() * 3.0 * f64::from(unit)).round() as f32;
        let shape = |across: f32, down: f32| match direction {
            0 => (across, 0.0),
            1 => (0.0, down),
            _ => (across, down),
        };
        let near = shape(-least as f32, -least as f32);
        let far = shape(-reach, -reach);
        let reference = shot(renderer, || minified_scene(unit, lead, near, scale));
        let got = shot(renderer, || minified_scene(unit, lead, far, scale));
        let (differing, first) = differences(&reference, &got);
        if differing > 0 {
            failures.push(format!(
                "case {case}: level {level}, moved {far:?}, lead {lead}, scale {scale}: \
                 {differing} pixels differ, first {first:?}"
            ));
        }
    }
    failures
}

// ---- a group in one texture or in tiles --------------------

/// A group (half opacity) holding [`bars`] of `unit` units and a member that
/// paints nothing, laid out after them and moved `(across, down)` by its
/// transform (to the bars' left edge first), viewed under `scale` about its
/// corner and moved to `(10, 10)`. Small, so that with its member near
/// (`unit` at most 16) it fits one texture of the 1 024 texels
/// [`force_tiles`] allows; with its member far it does not, and is drawn in
/// tiles. Moved far along an axis, the member is scaled up along that axis
/// only (as [`End::Flung`] is, so that `f32` still holds it there).
fn small_group_scene(unit: f32, (across, down): (f32, f32), scale: f32) -> El<'static> {
    let stretch = |by: f32| (by.abs() / 1e5).max(1.0);
    let member = layer(
        container(space().width(10.0).height(10.0))
            .style(|_| container::Style::default().background(Color::TRANSPARENT)),
    )
    .transform(
        TransformList::new()
            .translate(across - 54.36 * unit, down)
            .scale(stretch(across), stretch(down)),
    )
    .transform_origin(TransformOrigin::TOP_LEFT);
    let content: El<'static> = row![bars(unit), member].into();
    unbounded(column![
        row![
            layer(content)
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
}

/// The property over a group small enough for one texture: a member moved
/// off to the left, up or both — by any amount up to `f32::MAX`'s
/// neighbourhood, past what one texture holds — never changes the view of
/// it from that with the member moved a little the same way (the group in
/// one texture where the view is at full resolution), at full size,
/// magnified and minified down to a sixteenth: a group is minified in
/// tiles whatever its overflow, and drawn alike from one texture or its
/// tiles at full resolution.
fn assert_one_texture_or_tiles_never_changes_the_view(renderer: fn() -> Renderer) {
    let failures = one_texture_or_tiles_failures(renderer, |_| true);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Former GPU corner regressions: both up and left, scale 0.25, units 8 and 4.
/// Also included in the complete property; retained as a focused control.
const CORNER_CASES: [usize; 2] = [13, 20];

/// The failures of the property's cases `run` keeps (the generator still
/// draws every case, so each keeps its numbers).
fn one_texture_or_tiles_failures(
    renderer: fn() -> Renderer,
    run: impl Fn(usize) -> bool,
) -> Vec<String> {
    force_tiles(true);
    let mut cases = Cases(SplitMix(0x0ce7_11e5));
    let mut failures = Vec::new();
    for case in 0..24 {
        // A level of detail from 0 (`unit` 1, at full size or magnified) to
        // 4 (`unit` 16), at several phases of its texels.
        let unit = [1.0, 2.0, 4.0, 8.0, 16.0][(cases.next() % 5) as usize];
        let scale = [2.0, 1.0, 0.8, 0.6, 0.45][(cases.next() % 5) as usize] / unit;
        let reach = if case % 2 == 0 {
            cases.log(1e4, 1e10)
        } else {
            cases.log(1e4, 3e38)
        } as f32;
        let direction = cases.next() % 3;
        let shape = |by: f32| match direction {
            0 => (-by, 0.0),
            1 => (0.0, -by),
            _ => (-by, -by),
        };
        if !run(case) {
            continue;
        }
        let before = surface_tile_records();
        let reference = shot(renderer, || small_group_scene(unit, shape(40.0), scale));
        let between = surface_tile_records();
        let got = shot(renderer, || small_group_scene(unit, shape(reach), scale));
        // The comparison is the one it means to be: the far member puts
        // the group in tiles, and at full resolution or magnified the near
        // one leaves it in one texture.
        let (near_tiles, far_tiles) = (between - before, surface_tile_records() - between);
        if far_tiles == 0 || (scale >= 1.0 && near_tiles != 0) {
            failures.push(format!(
                "case {case}: unit {unit}, scale {scale}: {near_tiles} and {far_tiles} \
                 surface tiles recorded"
            ));
        }
        let (differing, first) = differences(&reference, &got);
        if differing > 0 {
            failures.push(format!(
                "case {case}: unit {unit}, moved {:?}, scale {scale}: {differing} pixels \
                 differ, first {first:?}",
                shape(reach)
            ));
        }
    }
    force_tiles(false);
    failures
}

// ---- gradient boxes reaching far, stops far along ----------

/// The near edge a gradient's detail is at.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Near {
    /// The box's top-left corner: the box is laid out from it.
    TopLeft,
    /// The box's right edge, at [`RIGHT_EDGE`] in the fill's own layout:
    /// the box reaches its whole width to the left of it.
    Right,
}

/// Where a right-anchored box's right edge is in its fill's layout: a
/// multiple of `f32`'s spacing at the widest such box drawn (`2^36`), so
/// that the box's left edge, `RIGHT_EDGE − width`, is exact.
const RIGHT_EDGE: f32 = 8192.0;

/// A gradient case: its gradient, its near edge, and whether its box
/// reaches far along x, y or both.
#[derive(Debug, Clone)]
struct FarGradient {
    name: &'static str,
    gradient: Gradient,
    near: Near,
    across: bool,
    down: bool,
}

fn lp(v: f32) -> LengthPercentage {
    LengthPercentage::px(v)
}

/// One-pixel black and white stripes, then a few colours, repeating:
/// detail at every pixel of the near edge.
fn stripes_and_colours(g: Gradient) -> Gradient {
    g.stop_at(Color::BLACK, LineOffset::from(LengthPercentage::px(0.0)))
        .stop_at(Color::BLACK, LineOffset::from(LengthPercentage::px(1.0)))
        .stop_at(Color::WHITE, LineOffset::from(LengthPercentage::px(1.0)))
        .stop_at(Color::WHITE, LineOffset::from(LengthPercentage::px(2.0)))
        .stop_at(
            Color::from_rgb(1.0, 0.0, 0.0),
            LineOffset::from(LengthPercentage::px(2.0)),
        )
        .stop_at(
            Color::from_rgb(0.0, 0.0, 1.0),
            LineOffset::from(LengthPercentage::px(7.0)),
        )
        .stop_at(
            Color::from_rgb(0.0, 0.8, 0.2),
            LineOffset::from(LengthPercentage::px(7.0)),
        )
        .stop_at(
            Color::from_rgb(0.9, 0.9, 0.1),
            LineOffset::from(LengthPercentage::px(12.0)),
        )
        .with_repeating(true)
}

/// [`stripes_and_colours`] with a period of 16 units, which divides
/// every box width drawn (powers of two from 2 048): the stripes at a box's
/// right edge are in the same phase in every one.
fn stripes_and_colours_16(g: Gradient) -> Gradient {
    stripes_and_colours(g).stop_at(
        Color::from_rgb(0.3, 0.1, 0.5),
        LineOffset::from(LengthPercentage::px(16.0)),
    )
}

fn far_gradients() -> Vec<FarGradient> {
    let case = |name, gradient, near, across, down| FarGradient {
        name,
        gradient: stripes_and_colours(gradient),
        near,
        across,
        down,
    };
    let corner = || Position::new(lp(0.0), lp(0.0));
    vec![
        case(
            "to right",
            Gradient::linear(Side::Right),
            Near::TopLeft,
            true,
            false,
        ),
        case(
            "to bottom",
            Gradient::linear(Side::Bottom),
            Near::TopLeft,
            false,
            true,
        ),
        case(
            "135°",
            Gradient::linear(iced::Degrees(135.0)),
            Near::TopLeft,
            true,
            true,
        ),
        case(
            "a circle at the corner",
            Gradient::radial(
                RadialShape::circle(CircleSize::Radius(lp(30.0))).with_center(corner()),
            ),
            Near::TopLeft,
            true,
            true,
        ),
        case(
            "a conic gradient at the corner",
            Gradient::conic(iced::Degrees(10.0), corner()),
            Near::TopLeft,
            true,
            true,
        ),
        case(
            "to left",
            Gradient::linear(Side::Left),
            Near::Right,
            true,
            false,
        ),
        // Round 7: the detail at the far end of a repeating line, 2^31 to
        // 2^36 units from its first stop (its origin moved by whole
        // periods to the one nearest the painted area, in `f64`).
        FarGradient {
            name: "to right, at the far edge",
            gradient: stripes_and_colours_16(Gradient::linear(Side::Right)),
            near: Near::Right,
            across: true,
            down: false,
        },
        case(
            "a circle at the right edge",
            Gradient::radial(
                RadialShape::circle(CircleSize::Radius(lp(30.0)))
                    .with_center(Position::new(LengthPercentage::fraction(1.0), lp(20.0))),
            ),
            Near::Right,
            true,
            false,
        ),
    ]
}

/// `case` in a box `extent` long where it reaches far (40 where not), as
/// a 100×40 fill showing its near edge (the box's corner, or its right
/// edge 50 units in), in a layer under `scale` placed at `(10, 10)`;
/// `frozen`, as a snapshot (rasterised once over its box).
fn far_gradient_scene(case: &FarGradient, extent: f32, scale: f32, frozen: bool) -> El<'static> {
    let (width, height) = (
        if case.across { extent } else { 100.0 },
        if case.down { extent } else { 40.0 },
    );
    let (fill_width, x, lead) = match case.near {
        Near::TopLeft => (100.0, 0.0, 0.0),
        Near::Right => (RIGHT_EDGE + 50.0, RIGHT_EDGE - width, RIGHT_EDGE - 50.0),
    };
    let fill = if frozen {
        gradient(GradientMix::frozen([(1.0, case.gradient.clone())]))
    } else {
        gradient(case.gradient.clone())
    };
    let fill: El<'static> = fill
        .gradient_box(Rectangle::new(
            iced::Point::new(x, 0.0),
            Size::new(width, height),
        ))
        .dither(false)
        .width(fill_width)
        .height(40.0)
        .into();
    placed(fill, lead, scale)
}

/// `content` in a layer under `scale`, its unit `lead` at `(10, 10)`.
fn placed(content: El<'static>, lead: f32, scale: f32) -> El<'static> {
    unbounded(column![
        row![
            layer(content)
                .transform(
                    TransformList::new()
                        .translate(10.0 - lead * scale, 10.0)
                        .scale(scale, scale),
                )
                .transform_origin(TransformOrigin::TOP_LEFT),
            space().width(WINDOW.width).height(1.0),
        ],
        space().width(1.0).height(WINDOW.height),
    ])
}

/// Review round 6, finding 3, as a property: a gradient box of any size,
/// from a 2 048-unit one to `f32::MAX`'s neighbourhood (to `2^36` where
/// the near edge is the box's right edge, which `f32` places exactly only
/// at multiples of its spacing there), shows the detail at its near edge
/// — one-pixel stripes, hard and soft colour changes — exactly as the
/// 2 048-unit box does: each field is measured from its own origin (a
/// linear line's start corner, a centre), placed on the device in `f64`.
/// Frozen (a snapshot's raster) too, in boxes up to `2^30` (a snapshot's
/// grid holds at most `2^31` texels a side, so a larger box is rasterised
/// coarser than a device pixel by design): its texels are placed and
/// sampled in `f64`, and uploaded to the GPU relative to the first one.
fn assert_far_gradient_boxes_keep_their_near_detail(renderer: fn() -> Renderer) {
    let mut cases = Cases(SplitMix(0x0f1e_1d5e));
    let mut failures = Vec::new();
    for gradient_case in far_gradients() {
        for case in 0..8 {
            let frozen = case >= 6;
            let extent = match (gradient_case.near, frozen) {
                (Near::TopLeft, false) => cases.log(5e3, 3e38),
                (Near::TopLeft, true) => cases.log(5e3, 1e9),
                // A power of two from 2^31 to 2^36.
                (Near::Right, false) => 2f64.powi(31 + (cases.next() % 6) as i32),
                // From 2^25 to 2^30.
                (Near::Right, true) => 2f64.powi(25 + (cases.next() % 6) as i32),
            } as f32;
            // The first case of each at 5e9, the reviewer's.
            let extent = if case == 0 && gradient_case.near == Near::TopLeft {
                5e9
            } else {
                extent
            };
            let scale = [1.0, 2.0, 0.5, 1.5][(cases.next() % 4) as usize];
            let reference = shot(renderer, || {
                far_gradient_scene(&gradient_case, 2048.0, scale, frozen)
            });
            let got = shot(renderer, || {
                far_gradient_scene(&gradient_case, extent, scale, frozen)
            });
            let (differing, first) = differences(&reference, &got);
            if differing > 0 {
                failures.push(format!(
                    "{}{} in a box {extent} long, scale {scale}: {differing} pixels differ, \
                     first {first:?}",
                    gradient_case.name,
                    if frozen { ", frozen" } else { "" }
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A named stop list and the offsets it is drawn at.
type StopCase<'a> = (&'a str, &'a [(Color, Option<f32>)], &'a [f32]);

/// `stops` (colour, position, `None` placed evenly between its
/// neighbours) at `offset` along a horizontal line, as a 100×40 fill whose
/// box starts `offset` units to its left (so the stops are on screen),
/// under `scale`.
fn offset_stops_scene(stops: &[(Color, Option<f32>)], offset: f32, scale: f32) -> El<'static> {
    let mut g = Gradient::linear(Side::Right);
    for &(colour, at) in stops {
        g = match at {
            Some(at) => g.stop_at(colour, LineOffset::from(LengthPercentage::px(offset + at))),
            None => g.stop(colour),
        };
    }
    let fill: El<'static> = gradient(g)
        .gradient_box(Rectangle::new(
            iced::Point::new(-offset, 0.0),
            Size::new(2.0 * offset + 100.0, 40.0),
        ))
        .dither(false)
        .width(100.0)
        .height(40.0)
        .into();
    placed(fill, 0.0, scale)
}

/// Review round 6, finding 4, and round 7, decision 2, on screen: stops
/// `1e5` to `1e9` along the line (its box starting that far off screen)
/// draw exactly as the same stops at the line's start. Identical stops
/// draw their colour (whole segments' moments are summed local to them,
/// see `filter::whole`); distinct ones, soft and hard, one unit apart and
/// more, keep every edge and ramp (a linear field is measured from its
/// first stop; from the line's start, `t` there was resolved to `f32`'s
/// spacing at the offset: 1/16 of a unit at 1e6, 64 at 1e9). Stops are
/// placed exactly where `f32` holds their positions (whole units to 1e7)
/// and, past that, evenly in `f64` between two it holds (`unit_ramps`).
fn assert_stops_far_along_the_line_keep_their_colours(renderer: fn() -> Renderer) {
    let grey = Color::from_rgb(0.5, 0.5, 0.5);
    let greys: Vec<(Color, Option<f32>)> = [0.0, 19.0, 22.0, 25.0, 31.0]
        .iter()
        .map(|&at| (grey, Some(at)))
        .collect();
    let soft = [
        (Color::from_rgb(1.0, 0.0, 0.0), Some(0.0)),
        (Color::from_rgb(0.0, 0.0, 1.0), Some(19.0)),
        (Color::from_rgb(0.0, 0.8, 0.2), Some(22.0)),
        (Color::from_rgb(0.9, 0.9, 0.1), Some(25.0)),
        (Color::from_rgb(0.2, 0.1, 0.6), Some(31.0)),
        (Color::WHITE, Some(90.0)),
    ];
    let colours = [
        Color::BLACK,
        Color::WHITE,
        Color::from_rgb(1.0, 0.0, 0.0),
        Color::from_rgb(0.0, 0.0, 1.0),
        Color::from_rgb(0.0, 0.8, 0.2),
        Color::from_rgb(0.9, 0.9, 0.1),
    ];
    // One-unit hard stripes of six colours over 48 units.
    let hard: Vec<(Color, Option<f32>)> = (0..48_u8)
        .flat_map(|k| {
            let colour = colours[usize::from(k % 6)];
            [
                (colour, Some(f32::from(k))),
                (colour, Some(f32::from(k) + 1.0)),
            ]
        })
        .collect();
    // One-unit soft ramps through the six colours over 64 units, the first
    // and last stop positioned, the rest evenly between them.
    let unit_ramps: Vec<(Color, Option<f32>)> = (0..=64_usize)
        .map(|k| {
            let at = (k == 0 || k == 64).then_some(k as f32);
            (colours[k % 6], at)
        })
        .collect();
    let mut failures = Vec::new();
    for scale in [1.0, 2.0, 0.5, 1.5] {
        let cases: [StopCase<'_>; 4] = [
            ("identical greys", &greys, &[1e5, 1e6, 1e7, 1e8, 1e9]),
            ("soft colours", &soft, &[1e5, 1e6, 1e7]),
            ("hard one-unit stripes", &hard, &[1e5, 1e6, 1e7]),
            ("one-unit ramps", &unit_ramps, &[1e6, 1e7, 1e8, 1e9]),
        ];
        for (name, stops, offsets) in cases {
            let reference = shot(renderer, || offset_stops_scene(stops, 0.0, scale));
            for &offset in offsets {
                let got = shot(renderer, || offset_stops_scene(stops, offset, scale));
                let (differing, first) = differences(&reference, &got);
                if differing > 0 {
                    failures.push(format!(
                        "{name} at {offset}, scale {scale}: {differing} pixels differ, \
                         first {first:?}"
                    ));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

// ---- a distant stop costs nearby stops no precision --------

const RED: Color = Color::from_rgb(1.0, 0.0, 0.0);
const BLUE: Color = Color::from_rgb(0.0, 0.0, 1.0);
/// CSS `green`.
const GREEN: Color = Color::from_rgb(0.0, 128.0 / 255.0, 0.0);
const YELLOW: Color = Color::from_rgb(0.9, 0.9, 0.1);
const PURPLE: Color = Color::from_rgb(0.4, 0.1, 0.6);

fn at(v: f32) -> LineOffset {
    LineOffset::from(LengthPercentage::px(v))
}

/// The stops near the view: blue at `lead`, green 100 after it (the
/// reviewer's `blue 0, green 100px` at `lead` 0); `detailed`, with a hint
/// and a hard stop between them as well.
fn near_stops(g: Gradient, lead: f32, detailed: bool) -> Gradient {
    let g = g.stop_at(BLUE, at(lead));
    let g = if detailed {
        g.hint(at(lead + 30.0))
            .stop_at(YELLOW, at(lead + 55.0))
            .stop_at(PURPLE, at(lead + 55.0))
    } else {
        g
    };
    g.stop_at(GREEN, at(lead + 100.0))
}

/// [`near_stops`] along `direction`, after a red stop at `distant` when it
/// is before them, or before one when it is after them: the reviewer's
/// `linear-gradient(red -1e9px, blue 0, green 100px)` is `to right`,
/// `lead` 0, `distant` −1e9.
fn with_distant(
    direction: impl Into<iced_texture_cache::iced_animate::gradient::Direction>,
    lead: f32,
    detailed: bool,
    distant: Option<f32>,
) -> Gradient {
    let mut g = Gradient::linear(direction);
    if let Some(distant) = distant.filter(|d| *d < lead) {
        g = g.stop_at(RED, at(distant));
    }
    g = near_stops(g, lead, detailed);
    if let Some(distant) = distant.filter(|d| *d > lead + 100.0) {
        g = g.stop_at(RED, at(distant));
    }
    g
}

/// `fill` (a gradient layer) as a 100×40 fill in a layer under `scale`,
/// placed at `(10, 10)`.
fn distant_scene(fill: iced_texture_cache::GradientLayer, scale: f32) -> El<'static> {
    placed(
        fill.dither(false).width(100.0).height(40.0).into(),
        0.0,
        scale,
    )
}

/// Review round 8, the regression: a stop far before (or after) the stops
/// in view, from 1e3 to 1e18 units away, along a horizontal, a vertical
/// and a diagonal line, the stops in view plain (the reviewer's `red
/// −1e9px, blue 0, green 100px`) or with a hint and a hard stop, draws
/// them exactly as they draw without it: the colour there does not
/// depend on it (between it and blue, within 20 units of blue, the ramp
/// is blue to well under a level from 1e6 on). Every position is measured
/// from a point near what is drawn, in `f64` before it is narrowed: from
/// the first stop, as in round 7, blue at 0 and green at 100 were 1e9 from
/// it and rounded to multiples of 64.
fn assert_a_distant_stop_keeps_nearby_stops_exact(renderer: fn() -> Renderer) {
    let mut failures = Vec::new();
    let directions: [(&str, iced_texture_cache::iced_animate::gradient::Direction); 3] = [
        ("to right", Side::Right.into()),
        ("to bottom", Side::Bottom.into()),
        ("135°", iced::Degrees(135.0).into()),
    ];
    let mut case = 0_usize;
    for (name, direction) in directions {
        for lead in [0.0, 20.0] {
            for detailed in [false, true] {
                let scale = [1.0, 2.0, 0.5, 1.5][case % 4];
                case += 1;
                let reference = shot(renderer, || {
                    distant_scene(
                        gradient(with_distant(direction, lead, detailed, None)),
                        scale,
                    )
                });
                for distance in [1e3_f32, 1e6, 1e9, 3e9, 1e12, 1e18] {
                    // Before blue (its ramp shows before `lead`: from 1e6 on,
                    // blue to under a level) and after green.
                    let mut placements = vec![lead + 100.0 + distance];
                    if lead == 0.0 || distance >= 1e6 {
                        placements.push(lead - distance);
                    }
                    for distant in placements {
                        let got = shot(renderer, || {
                            distant_scene(
                                gradient(with_distant(direction, lead, detailed, Some(distant))),
                                scale,
                            )
                        });
                        let (differing, first) = differences(&reference, &got);
                        if differing > 0 {
                            failures.push(format!(
                                "{name}, lead {lead}, detailed {detailed}, a stop at {distant}, \
                                 scale {scale}: {differing} pixels differ, first {first:?}"
                            ));
                        }
                    }
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Review round 8, the regression animated: the distant stop moving
/// (a spring between −1e9, −3e9, −1.3e9 and −2.7e10, so its position is
/// a new value at every frame) while the view stays where it is: every
/// frame is the view without it — no frame moves a nearby stop, none
/// flickers.
fn assert_a_moving_distant_stop_never_moves_the_view(renderer: fn() -> Renderer) {
    use iced_texture_cache::iced_animate::{Motion, curves, key};
    for (lead, detailed) in [(0.0, false), (20.0, true)] {
        let reference = shot(renderer, || {
            distant_scene(
                gradient(with_distant(Side::Right, lead, detailed, None)),
                1.0,
            )
        });
        let motion = Motion::new();
        let mut window = Window::new(renderer());
        // Declarations on the window's synthetic clock, never the wall clock.
        iced_animate::testing::declare_at(&motion, Some(window.now));
        let targets = [-1e9_f32, -3e9, -1.3e9, -2.7e10];
        let (mut moving, mut failures) = (0, Vec::new());
        for frame in 0..48 {
            let target = with_distant(Side::Right, lead, detailed, Some(targets[frame / 12]));
            let anim = motion.to(key!(), curves::QUICK, target);
            if anim.is_animating() {
                moving += 1;
            }
            let got = window.frame(motion.host(distant_scene(gradient(anim), 1.0)).into());
            // The first frame records, the second shows it.
            if frame == 0 {
                continue;
            }
            let (differing, first) = differences(&reference, &got);
            if differing > 0 {
                failures.push(format!(
                    "lead {lead}: frame {frame}: {differing} pixels differ, first {first:?}"
                ));
            }
        }
        assert!(moving >= 12, "the distant stop moves: {moving} frames");
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }
}

/// Stops through 2 000 units, after a red one 1e9 before them: the
/// reviewer's blue and green with a hint and a hard stop between, then a
/// hard stop and a ramp every 100 units, so that every view of the line
/// has detail.
fn long_line() -> Gradient {
    let colours = [GREEN, YELLOW, PURPLE, BLUE, Color::WHITE, Color::BLACK];
    let mut g = with_distant(Side::Right, 0.0, true, Some(-1e9));
    for k in 1..20_u8 {
        let x = f32::from(k) * 100.0;
        g = g
            .stop_at(colours[usize::from(k) % 6], at(x + 37.0))
            .stop_at(colours[usize::from(k + 1) % 6], at(x + 37.0));
    }
    g
}

/// A repeating line whose first stop is 2³⁰ units before the box: sixteen
/// colours evenly spread over a period of 128 units (positioned in `f64`
/// between the first and last, which `f32` holds there).
fn far_repeat() -> Gradient {
    let colours = [GREEN, YELLOW, PURPLE, BLUE, Color::WHITE, Color::BLACK, RED];
    let first = -(2f32.powi(30));
    let mut g = Gradient::linear(Side::Right).stop_at(colours[0], at(first));
    for k in 1..15 {
        g = g.stop(colours[k % 7]);
    }
    g.stop_at(colours[0], at(first + 128.0))
        .with_repeating(true)
}

/// The gradients the origin-independence properties draw.
fn independence_gradients() -> [(&'static str, Gradient); 3] {
    [
        (
            "the reviewer's",
            with_distant(Side::Right, 0.0, false, Some(-1e9)),
        ),
        ("a long line after a distant stop", long_line()),
        ("a repeat 2^30 from its first stop", far_repeat()),
    ]
}

/// `g` over a 4 000×40 box whose left edge is `scroll` units left of a
/// 120×40 fill at `(0, 10)`, drawn directly (no layer).
fn scrolled(g: &Gradient, scroll: f32) -> El<'static> {
    column![
        space().width(1.0).height(10.0),
        gradient(g.clone())
            .gradient_box(Rectangle::new(
                iced::Point::new(-scroll, 0.0),
                Size::new(4000.0, 40.0),
            ))
            .dither(false)
            .width(120.0)
            .height(40.0),
    ]
    .into()
}

/// A gradient drawn from another origin evaluates its positions in `f32`
/// from another point: the GPU's rounding, nothing more.
const ORIGIN: luminate_testkit::Tolerance = luminate_testkit::tolerance::GPU_VS_REFERENCE
    .because("a gradient measured from another origin: f32 rounding, <= 2 levels");

/// The pixels of `a` and `b` showing the same point, `b`'s `dx` device
/// pixels left of `a`'s, that differ by more than [`ORIGIN`] in a channel,
/// and how far they differ at most.
fn shifted_differences(a: &[u8], b: &[u8], dx: usize) -> (usize, u8) {
    let width = WINDOW.width as usize;
    let (mut count, mut most) = (0, 0);
    for y in 0..WINDOW.height as usize {
        for x in dx..width {
            let (i, j) = ((y * width + x) * 4, (y * width + x - dx) * 4);
            let worst = (0..3)
                .map(|c| a[i + c].abs_diff(b[j + c]))
                .max()
                .unwrap_or(0);
            most = most.max(worst);
            if worst > ORIGIN.levels {
                count += 1;
            }
        }
    }
    (count, most)
}

/// Review round 8, origin independence under scrolling: a line scrolled
/// by whole pixels (1 to 1 499, across the 256-pixel squares the software
/// path localises over) draws the pixels it shared with the view before
/// alike, whatever point each draw measures its positions from.
fn assert_scrolling_keeps_the_pixels_it_shows(renderer: fn() -> Renderer) {
    let mut failures = Vec::new();
    let mut worst = 0;
    for (name, g) in independence_gradients() {
        let base = 900.0;
        let reference = shot(renderer, || scrolled(&g, base));
        for by in [1_u16, 3, 64, 100, 255, 256, 257, 1000, 1499] {
            let by = f32::from(by);
            // Past the window's width nothing is shared with the reference:
            // there, two views 60 pixels apart.
            let (from, dx) = if by < WINDOW.width {
                (reference.clone(), by)
            } else {
                (shot(renderer, || scrolled(&g, base - by + 60.0)), 60.0)
            };
            let got = shot(renderer, || scrolled(&g, base - by));
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let (count, most) = shifted_differences(&got, &from, dx as usize);
            worst = worst.max(most);
            if count > 0 {
                failures.push(format!(
                    "{name}: scrolled {by}: {count} pixels differ ({})",
                    ORIGIN.reason
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// [`scrolled`]'s paint, drawn directly into a renderer reset to the
/// window, its visible part `visible` (as a viewport clips it), read back
/// over black.
fn clipped(renderer: &mut Renderer, g: &Gradient, scroll: f32, visible: Rectangle) -> Vec<u8> {
    use iced_texture_cache::GradientRenderer as _;
    let shape = Rectangle::new(iced::Point::new(0.0, 10.0), Size::new(120.0, 40.0));
    let gradient_box = Rectangle::new(iced::Point::new(-scroll, 10.0), Size::new(4000.0, 40.0));
    let resolved = std::sync::Arc::new(g.resolve(gradient_box.size()).expect("valid"));
    let paint = iced_texture_cache::GradientPaint::new(resolved, shape)
        .with_gradient_box(gradient_box)
        .with_dither(false)
        .with_visible(visible);
    let cache = iced_texture_cache::GradientCache::default();
    let physical = Size::new(WINDOW.width as u32, WINDOW.height as u32);
    let mut out = Vec::new();
    for _ in 0..2 {
        renderer.reset(Rectangle::with_size(WINDOW));
        renderer.draw_gradient(&paint, &cache);
        out = crate::digest::note(renderer.screenshot(physical, 1.0, Color::BLACK));
    }
    out
}

/// Review round 8, origin independence under clip changes and moved
/// origins: the same paint seen through different visible rectangles —
/// each draw measures from a point near what it shows, so a clip moves
/// that point — draws the pixels each shows alike.
fn assert_clip_changes_keep_the_pixels_they_show(renderer: fn() -> Renderer) {
    let r =
        |x: f32, y: f32, w: f32, h: f32| Rectangle::new(iced::Point::new(x, y), Size::new(w, h));
    let clips = [
        r(3.0, 0.0, 50.0, 90.0),
        r(60.0, 15.0, 60.0, 30.0),
        r(17.0, 11.0, 76.0, 46.0),
        r(119.0, 10.0, 1.0, 40.0),
        r(0.0, 0.0, 1.0, 90.0),
    ];
    let mut failures = Vec::new();
    let mut worst = 0;
    let mut renderer = renderer();
    for (name, g) in independence_gradients() {
        for scroll in [0.0, 900.0, 1873.0] {
            let whole = clipped(&mut renderer, &g, scroll, Rectangle::with_size(WINDOW));
            for clip in clips {
                let part = clipped(&mut renderer, &g, scroll, clip);
                let width = WINDOW.width as usize;
                let mut count = 0;
                for y in clip.y as usize..(clip.y + clip.height) as usize {
                    for x in clip.x as usize..(clip.x + clip.width) as usize {
                        let i = (y * width + x) * 4;
                        let most = (0..3)
                            .map(|c| whole[i + c].abs_diff(part[i + c]))
                            .max()
                            .unwrap_or(0);
                        worst = worst.max(most);
                        if most > ORIGIN.levels {
                            count += 1;
                        }
                    }
                }
                if count > 0 {
                    failures.push(format!(
                        "{name}, scrolled {scroll}, clipped to {clip:?}: {count} pixels differ ({})",
                        ORIGIN.reason
                    ));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Review round 8, origin independence across tiles: a layer 4 000 units
/// wide holding [`long_line`] and [`far_repeat`], viewed across its first
/// tile boundary (1 024) and further on, draws the same whether it is
/// recorded whole or in tiles (each tile its own draw, from its own
/// point): no seam at the boundaries.
fn assert_tile_splits_keep_the_pixels_they_show(renderer: fn() -> Renderer) {
    let mut failures = Vec::new();
    for (name, g) in independence_gradients() {
        for lead in [980.0, 2030.0, 3070.0] {
            let scene = || {
                let fill: El<'static> = gradient(g.clone())
                    .dither(false)
                    .width(4000.0)
                    .height(40.0)
                    .into();
                placed(fill, lead, 1.0)
            };
            force_tiles(false);
            let whole = shot(renderer, scene);
            force_tiles(true);
            let tiled = shot(renderer, scene);
            force_tiles(false);
            let (differing, first) = differences(&whole, &tiled);
            if differing > 0 {
                failures.push(format!(
                    "{name} at {lead}: {differing} pixels differ, first {first:?}"
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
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
                luminate_testkit::gpu::wgpu_default()
            }
            $(
                #[test]
                #[ignore = "needs a GPU adapter"]
                fn $name() {
                    $assert(headless_wgpu);
                }
            )*

            /// The reviewer's case is the same picture on both backends.
            #[test]
            #[ignore = "needs a GPU adapter"]
            fn both_backends_show_the_far_spacer_case_alike() {
                let far = Far {
                    reach: (1e10, 0.0),
                    end: End::Empty,
                };
                let cpu = shot(headless_tiny_skia, || scene(0.0, Some(far), 1.0));
                let gpu = shot(headless_wgpu, || scene(0.0, Some(far), 1.0));
                let (differing, first) = differences(&cpu, &gpu);
                assert_eq!(differing, 0, "first {first:?}");
            }

            /// Review round 8: the reviewer's case, and the lines the
            /// origin-independence properties draw, are the same pictures
            /// on both backends (the GPU measuring each draw from one
            /// point, the software path from one per 256-pixel square).
            #[test]
            #[ignore = "needs a GPU adapter"]
            fn both_backends_draw_distant_stops_alike() {
                // Every pixel here is a ramp box-filtered over the pixel,
                // and each backend filters in its own storage space
                // (tiny-skia sRGB-encoded values, wgpu linear light), so
                // they part by design where a ramp is steep near black (a
                // green-to-yellow ramp's first pixel: 13.45 encoded, 14.6
                // in linear light). Tolerance: CROSS_BACKEND, 8
                // levels on filtered pixels; a misplaced distant stop is
                // off by far more (a stop 1 px off moves this ramp 27).
                let differences = |a: &[u8], b: &[u8]| {
                    let mut count = 0;
                    let mut first = None;
                    for (i, (p, q)) in a.chunks(4).zip(b.chunks(4)).enumerate() {
                        if p.iter().zip(q).any(|(x, y)| x.abs_diff(*y) > luminate_testkit::tolerance::CROSS_BACKEND.levels) {
                            count += 1;
                            first.get_or_insert((i, [p[0], p[1], p[2]], [q[0], q[1], q[2]]));
                        }
                    }
                    (count, first)
                };
                let mut failures = Vec::new();
                for distant in [-1e9_f32, -3e9, 1e9, -1e18] {
                    for detailed in [false, true] {
                        let scene = || {
                            distant_scene(
                                gradient(with_distant(Side::Right, 0.0, detailed, Some(distant))),
                                1.0,
                            )
                        };
                        let cpu = shot(headless_tiny_skia, scene);
                        let gpu = shot(headless_wgpu, scene);
                        let (differing, first) = differences(&cpu, &gpu);
                        if differing > 0 {
                            failures.push(format!(
                                "a stop at {distant}, detailed {detailed}: {differing} pixels \
                                 differ, first {first:?}"
                            ));
                        }
                    }
                }
                for (name, g) in independence_gradients() {
                    for scroll in [0.0, 900.0, 1873.0] {
                        let cpu = shot(headless_tiny_skia, || scrolled(&g, scroll));
                        let gpu = shot(headless_wgpu, || scrolled(&g, scroll));
                        let (differing, first) = differences(&cpu, &gpu);
                        if differing > 0 {
                            failures.push(format!(
                                "{name}, scrolled {scroll}: {differing} pixels differ, \
                                 first {first:?}"
                            ));
                        }
                    }
                }
                assert!(failures.is_empty(), "{}", failures.join("\n"));
            }
        }
    };
}

on_both! {
    a_far_spacer_leaves_the_view_alone => assert_a_far_spacer_leaves_the_view_alone,
    overflow_on_the_left_keeps_coarse_texels_in_phase =>
        assert_overflow_on_the_left_keeps_coarse_texels_in_phase,
    far_content_never_changes_the_view => assert_far_content_never_changes_the_view,
    far_gradient_boxes_keep_their_near_detail =>
        assert_far_gradient_boxes_keep_their_near_detail,
    stops_far_along_the_line_keep_their_colours =>
        assert_stops_far_along_the_line_keep_their_colours,
    a_distant_stop_keeps_nearby_stops_exact => assert_a_distant_stop_keeps_nearby_stops_exact,
    a_moving_distant_stop_never_moves_the_view =>
        assert_a_moving_distant_stop_never_moves_the_view,
    scrolling_keeps_the_pixels_it_shows => assert_scrolling_keeps_the_pixels_it_shows,
    clip_changes_keep_the_pixels_they_show => assert_clip_changes_keep_the_pixels_they_show,
    tile_splits_keep_the_pixels_they_show => assert_tile_splits_keep_the_pixels_they_show,
}

/// [`assert_one_texture_or_tiles_never_changes_the_view`]: every case on
/// both backends, including the formerly excluded GPU corner cases.
mod one_texture_or_tiles {
    use super::*;

    fn headless_wgpu() -> Renderer {
        luminate_testkit::gpu::wgpu_default()
    }

    #[test]
    fn never_changes_the_view() {
        assert_one_texture_or_tiles_never_changes_the_view(headless_tiny_skia);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn never_changes_the_view_on_wgpu() {
        assert_one_texture_or_tiles_never_changes_the_view(headless_wgpu);
    }

    /// Cases 13 and 20 previously differed around (9, 9).
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn corner_on_two_tile_partitions_on_wgpu() {
        let failures =
            one_texture_or_tiles_failures(headless_wgpu, |case| CORNER_CASES.contains(&case));
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }
}
