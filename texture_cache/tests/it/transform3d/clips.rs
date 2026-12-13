//! Deep clips: nests of turned clips of any depth clip exactly as the
//! geometry says, on every backend, frame after frame.
//!
//! A nest is `n` layers about one centre, each turned `step` from its
//! parent and clipping its content to a square just inside its box: the
//! member at its heart is cut by `n` squares turned `step`, `2·step`, …
//! `n·step`, a polygon of up to `4n` edges — five squares at 18°, ten at
//! 9°, past the 16 vertices a clip used to keep. The expected frame is
//! computed here from those squares alone: their intersection, in `f64`,
//! and the covered fraction of each device pixel. Composition runs integrate
//! the pixel area and use a 32 × 32 stratified sample for dense arrangements.
//! Separate GPU composites multiply the edges' signed-distance ramps.
//! The member is white, larger than every square, over black. Each backend
//! blends in its own space (linear light on wgpu, encoded bytes on tiny-skia).
//!
//! The counters and settings are the drawing thread's (see `testing`), so
//! the tests run in parallel.
#![cfg(all(feature = "tiny-skia", feature = "canvas"))]

// The f64 references (`luminate_testkit::space`), named apart from iced's `space` widget.
use luminate_testkit::space as model;

use model::{Space, clip, composite, into_transparent, opaque_over};

use std::time::Duration;

use iced::advanced::Renderer as _;
use iced::advanced::clipboard;
use iced::advanced::renderer::{self, Headless};
use iced::time::Instant;
use iced::widget::{button, container, scrollable, slider, space};
use iced::{Color, Degrees, Event, Padding, Point, Rectangle, Size, mouse, window};
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::stack;
use iced_texture_cache::testing::{clip_allocations, headless_tiny_skia};
use iced_texture_cache::transform::TransformList;
use iced_texture_cache::{Renderer, layer};

/// Tests here whose GPU renderer is expected to use more than the file's
/// default video memory (`headless_wgpu`): none.
const GPU_MIB: &[(&str, u64)] = &[];

type El<'a> = iced_texture_cache::Element<'a, ()>;

fn solid(colour: Color, width: f32, height: f32) -> El<'static> {
    container(space())
        .width(width)
        .height(height)
        .style(move |_| container::Style::default().background(colour))
        .into()
}

struct Window {
    size: Size,
    renderer: Renderer,
    cache: Option<user_interface::Cache>,
    now: Instant,
}

impl Window {
    fn new(renderer: Renderer, size: Size) -> Self {
        Self {
            size,
            renderer,
            cache: Some(user_interface::Cache::default()),
            now: Instant::now(),
        }
    }

    fn frame(&mut self, root: El<'_>) -> Vec<u8> {
        self.now += Duration::from_millis(16);
        let cache = self.cache.take().expect("returned after every frame");
        let mut ui: UserInterface<'_, (), iced::Theme, Renderer> =
            UserInterface::build(root, self.size, cache, &mut self.renderer);
        let _ = ui.update(
            &[Event::Window(window::Event::RedrawRequested(self.now))],
            mouse::Cursor::Unavailable,
            &mut self.renderer,
            &mut clipboard::Null,
            &mut Vec::new(),
        );
        self.renderer.reset(Rectangle::with_size(self.size));
        ui.draw(
            &mut self.renderer,
            &iced::Theme::Light,
            &renderer::Style {
                text_color: Color::BLACK,
            },
            mouse::Cursor::Unavailable,
        );
        self.cache = Some(ui.into_cache());
        let physical = Size::new(self.size.width as u32, self.size.height as u32);
        crate::digest::note(self.renderer.screenshot(physical, 1.0, Color::WHITE))
    }
}

/// One nest of `side` × `side`: `depth` layers about one centre, each
/// turned `step` degrees from its parent and clipping its content one pixel
/// inside its box (level `k`, from 1 outermost, clips to `side − 2k`
/// square); at its heart a white member scaled to twice its box, so its own
/// edges lie outside every clip.
fn nest(depth: usize, step: f32, side: f32) -> El<'static> {
    let inner_side = side - 2.0 * depth as f32;
    let mut inner: El<'static> = layer(solid(Color::WHITE, inner_side, inner_side))
        .transform(TransformList::new().scale(2.0, 2.0))
        .into();
    for level in (1..=depth).rev() {
        let clip = side - 2.0 * level as f32;
        // A scrollable clips its content in a clip layer of its own (a
        // container's `clip` only narrows the viewport it hands down).
        let hidden = || scrollable::Scrollbar::new().width(0).scroller_width(0);
        // Its content a pixel larger to the right and below, so it
        // overflows: iced clips a scrollable only then.
        let overflowing = container(inner).padding(Padding::default().right(1).bottom(1));
        let clipped = scrollable(overflowing)
            .direction(scrollable::Direction::Both {
                vertical: hidden(),
                horizontal: hidden(),
            })
            .width(clip)
            .height(clip);
        // One pixel inside the layer's box: a clip that holds all of the
        // viewport a layer's content is drawn for is not told from the
        // layer iced's `Stack` opens over it, and clips nothing.
        inner = layer(container(clipped).padding(1))
            .transform(TransformList::new().rotate(Degrees(step)))
            .into();
    }
    inner
}

/// A grid of `columns` × `rows` nests, `side` apart, over black; at
/// `opacity`, as one group, when below one.
fn scene(
    columns: usize,
    rows: usize,
    depth: usize,
    step: f32,
    side: f32,
    opacity: f32,
) -> El<'static> {
    let grid = iced::widget::column(
        (0..rows).map(|_| iced::widget::row((0..columns).map(|_| nest(depth, step, side))).into()),
    );
    let width = columns as f32 * side;
    let height = rows as f32 * side;
    let content: El<'static> = stack![solid(Color::BLACK, width, height), grid].into();
    if opacity < 1.0 {
        layer(content).opacity(opacity).into()
    } else {
        content
    }
}

/// The clip of a nest `depth` deep, `step` degrees a level, `side` wide,
/// centred on `centre` (device pixels), as a polygon: the intersection of
/// its squares (level `k` is `side − 2k` square, turned `k · step`).
fn nest_polygon(depth: usize, step: f32, side: f32, centre: (f64, f64)) -> clip::Polygon {
    let mut polygon: Option<clip::Polygon> = None;
    for k in 1..=depth {
        let edge = f64::from(side) - 2.0 * k as f64;
        let square = clip::turned_rect(centre, (edge, edge), f64::from(step) * k as f64, centre);
        polygon = Some(match polygon {
            None => square,
            Some(polygon) => clip::cut(&polygon, &square),
        });
    }
    polygon.expect("a nest is at least one deep")
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ClipPath {
    CompositionRun,
    PlaneStorage,
}

/// Independent dense-coverage reference. Only edges crossing the pixel can
/// affect its strata; the caller has already found a partial intersection.
fn stratified_area(planes: &[(f64, f64, f64)], x: u32, y: u32) -> f64 {
    let edges: Vec<_> = planes
        .iter()
        .filter_map(|&(a, b, c)| {
            let origin = a * f64::from(x) + b * f64::from(y) + c;
            (origin + a.min(0.0) + b.min(0.0) < 0.0).then_some((a, b, origin))
        })
        .collect();
    let mut hits = 0;
    for row in 0..32 {
        for col in 0..32 {
            let u = (f64::from(32 * col + (13 * row) % 32) + 0.5) / 1024.0;
            let v = (f64::from(32 * row + (19 * col) % 32) + 0.5) / 1024.0;
            hits += i32::from(edges.iter().all(|&(a, b, c)| a * u + b * v + c >= 0.0));
        }
    }
    f64::from(hits) / 1024.0
}

/// The bytes each pixel of the grid may hold in `space` (every channel
/// alike: the member is white), as inclusive ranges: white covered by its
/// nest's clip over black — and, in a group at `opacity`, that stored in
/// the group's surface, then composited at `opacity` over the window's
/// white.
fn expected(space: Space, case: &Case, path: ClipPath) -> Vec<[(u8, u8); 2]> {
    let Case {
        columns,
        rows,
        depth,
        step,
        side,
        opacity,
        ..
    } = *case;
    let (width, height) = (
        (columns as f32 * side) as usize,
        (rows as f32 * side) as usize,
    );
    let nests: Vec<clip::Polygon> = (0..rows * columns)
        .map(|i| {
            let (column, row) = (i % columns, i / columns);
            let centre = (
                (column as f64 + 0.5) * f64::from(side),
                (row as f64 + 0.5) * f64::from(side),
            );
            nest_polygon(depth, step, side, centre)
        })
        .collect();
    let planes: Vec<_> = nests.iter().map(|nest| clip::half_planes(nest)).collect();
    let mut out = Vec::with_capacity(width * height);
    for y in 0..height {
        for x in 0..width {
            let (column, row) = (x / side as usize, y / side as usize);
            let nest = row * columns + column;
            let covered = match path {
                ClipPath::CompositionRun => clip::area(&nests[nest], x as u32, y as u32),
                ClipPath::PlaneStorage => clip::coverage(&planes[nest], x as u32, y as u32),
            };
            let analytic = opaque_over(space, 255, covered, 0);
            // A run may cross the arrangement budget where several layers
            // inherit the same edge. Only the independently rounded sample
            // is an alternative to the analytic store. Intermediate bytes
            // need not be valid stores of either coverage.
            let sampled = if path == ClipPath::CompositionRun && covered > 0.0 && covered < 1.0 {
                let fraction = stratified_area(&planes[nest], x as u32, y as u32);
                let byte = space.over(255, fraction, 0).round() as u8;
                (byte, byte)
            } else {
                analytic
            };
            out.push([analytic, sampled].map(|(lo, hi)| {
                if opacity < 1.0 {
                    (lo..=hi)
                        .map(|t| opaque_over(space, t, f64::from(opacity), 255))
                        .fold((u8::MAX, u8::MIN), |(a, b), (c, d)| (a.min(c), b.max(d)))
                } else {
                    (lo, hi)
                }
            }));
        }
    }
    out
}

/// The pixels of `shot` (`width` wide) whose colour channels are not in
/// their `expected` range: how many, and the first few.
fn misses<const N: usize>(
    shot: &[u8],
    expected: impl IntoIterator<Item = [(u8, u8); N]>,
    width: usize,
) -> (usize, Vec<String>) {
    let (mut count, mut first) = (0, Vec::new());
    for (index, ranges) in expected.into_iter().enumerate() {
        let at = index * 4;
        let got = &shot[at..at + 3];
        if !ranges
            .iter()
            .any(|&(lo, hi)| got.iter().all(|g| (lo..=hi).contains(g)))
        {
            count += 1;
            if first.len() < 6 {
                first.push(format!(
                    "({}, {}) {got:?} want one of {ranges:?}",
                    index % width,
                    index / width
                ));
            }
        }
    }
    (count, first)
}

struct Case {
    name: &'static str,
    columns: usize,
    rows: usize,
    depth: usize,
    step: f32,
    side: f32,
    opacity: f32,
}

const CASES: [Case; 4] = [
    // Five squares, 18° apart.
    Case {
        name: "five",
        columns: 1,
        rows: 1,
        depth: 5,
        step: 18.0,
        side: 160.0,
        opacity: 1.0,
    },
    // Ten, 9° apart.
    Case {
        name: "ten",
        columns: 1,
        rows: 1,
        depth: 10,
        step: 9.0,
        side: 160.0,
        opacity: 1.0,
    },
    // In a group at half opacity: its surface records the clipped members,
    // and the opacity applies once.
    Case {
        name: "group",
        columns: 1,
        rows: 1,
        depth: 10,
        step: 9.0,
        side: 160.0,
        opacity: 0.5,
    },
    // Thirty-six ten-deep nests: thousands of planes a frame, more than
    // the GPU's clip storage first holds.
    Case {
        name: "many",
        columns: 6,
        rows: 6,
        depth: 10,
        step: 9.0,
        side: 40.0,
        opacity: 1.0,
    },
];

/// Every case, four frames each in one window: each frame exactly the
/// geometry in the backend's own space (see [`expected`]), and the same as
/// the first — the retained
/// scene (and the group's retained surface)
/// survive; at rest, no clip is allocated again. Returns the last frame of
/// each case.
fn assert_deep_clips_are_exact(renderer: fn() -> Renderer, _path: ClipPath) -> Vec<Vec<u8>> {
    let mut shots = Vec::new();
    for case in &CASES {
        let Case {
            name,
            columns,
            rows,
            depth,
            step,
            side,
            opacity,
        } = *case;
        let size = Size::new(columns as f32 * side, rows as f32 * side);
        let mut window = Window::new(renderer(), size);
        let space = Space::of(&window.renderer);
        let want = expected(space, case, ClipPath::PlaneStorage);
        let first = window.frame(scene(columns, rows, depth, step, side, opacity));
        let (count, at) = misses(&first, want, size.width as usize);
        assert!(
            count == 0,
            "{name} ({space:?}): {count} pixels off the geometry, first {at:?}"
        );
        let _ = window.frame(scene(columns, rows, depth, step, side, opacity));
        let allocated = clip_allocations();
        for frame in 2..4 {
            let shot = window.frame(scene(columns, rows, depth, step, side, opacity));
            assert!(
                shot == first,
                "{name}: frame {frame} differs from the first"
            );
        }
        assert_eq!(
            clip_allocations(),
            allocated,
            "{name}: an unchanged clip allocated again"
        );
        shots.push(first);
    }
    shots
}

#[test]
fn deep_clips_are_exact() {
    let _ = assert_deep_clips_are_exact(headless_tiny_skia, ClipPath::CompositionRun);
}

mod gpu {
    use super::*;

    fn headless_wgpu() -> Renderer {
        luminate_testkit::gpu::wgpu_for(GPU_MIB, 288)
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn deep_clips_are_exact() {
        let _ = assert_deep_clips_are_exact(headless_wgpu, ClipPath::CompositionRun);
    }

    /// Clip storage past the device's limit (simulated: 64 planes; the
    /// `many` case has thousands): one storage, no pages and no fallback,
    /// so a composite whose planes do not fit is not drawn (and logged).
    /// Never a validation error; the scenes are white over black, so a
    /// skipped composite can only leave a pixel darker than drawn without
    /// the limit (exact comparison: the same pipeline draws the rest), and
    /// some case loses composites.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn clips_past_the_storage_limit_are_skipped() {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                iced_texture_cache::testing::simulate_clip_plane_limit(None);
            }
        }
        let _reset = Reset;
        let unlimited = assert_deep_clips_are_exact(headless_wgpu, ClipPath::PlaneStorage);
        iced_texture_cache::testing::simulate_clip_plane_limit(Some(64));
        let mut skipped = 0;
        for (case, unlimited) in CASES.iter().zip(&unlimited) {
            let size = Size::new(
                case.columns as f32 * case.side,
                case.rows as f32 * case.side,
            );
            let mut window = Window::new(headless_wgpu(), size);
            let shot = window.frame(scene(
                case.columns,
                case.rows,
                case.depth,
                case.step,
                case.side,
                case.opacity,
            ));
            for (limited, full) in shot.chunks(4).zip(unlimited.chunks(4)) {
                assert!(
                    limited.iter().zip(full).all(|(l, f)| l <= f),
                    "{}: {limited:?} is brighter than {full:?}",
                    case.name
                );
            }
            skipped += usize::from(shot != *unlimited);
        }
        assert!(skipped > 0, "a case past 64 planes lost composites");
    }

    /// Overlapping clipped composites (two nests, one over the other, the
    /// upper at 0.7) and moving clips (the nest turned further each
    /// frame), on wgpu and in software, against the geometry in each
    /// backend's blending space.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn overlapping_clips_move_as_planes_do() {
        let size = Size::new(160.0, 160.0);
        let overlapping = |step: f32| -> El<'static> {
            stack![
                solid(Color::BLACK, 160.0, 160.0),
                container(nest(5, step, 120.0)).padding(Padding::default().left(4).top(4)),
                layer(
                    container(nest(6, step * 0.8, 120.0))
                        .padding(Padding::default().left(36).top(30))
                )
                .opacity(0.7),
            ]
            .into()
        };
        let run = |renderer: fn() -> Renderer| -> Vec<Vec<u8>> {
            let mut window = Window::new(renderer(), size);
            (0..4)
                .map(|frame| {
                    let step = 12.0 + 4.5 * frame as f32;
                    let shot = window.frame(overlapping(step));
                    // Exact: the same frame drawn again by the same pipeline.
                    assert!(
                        window.frame(overlapping(step)) == shot,
                        "frame {frame}: unchanged clips drew differently"
                    );
                    shot
                })
                .collect()
        };
        let planes = run(headless_wgpu);
        let cpu = run(headless_tiny_skia);
        for frame in 0..4 {
            let step = 12.0 + 4.5 * frame as f32;
            let gpu_space = if iced_texture_cache::CACHE_FORMAT.is_srgb() {
                Space::Linear
            } else {
                Space::Encoded
            };
            let gpu_want = overlapping_expected(gpu_space, step);
            let cpu_want = overlapping_expected(Space::Encoded, step);
            for (path, shot, want) in [
                ("planes", &planes[frame], &gpu_want),
                ("software", &cpu[frame], &cpu_want),
            ] {
                let (count, at) = misses(shot, want.iter().map(|&range| [range]), 160);
                assert!(
                    count == 0,
                    "frame {frame} ({path}): {count} pixels off the geometry, first {at:?}"
                );
            }
        }
        assert!(
            planes.windows(2).all(|pair| pair[0] != pair[1]),
            "the clips moved on every step"
        );
    }

    /// The bytes each pixel of `overlapping_clips_move_as_planes_do`'s
    /// scene may hold in `space`: over black, the lower nest's white at its
    /// clip's coverage; over that, the upper nest's white at its coverage
    /// stored in the group's transparent surface (`space::into_transparent`),
    /// composited at 0.7.
    fn overlapping_expected(space: Space, step: f32) -> Vec<(u8, u8)> {
        // Both backends multiply the clip's plane ramps (`clip.rs`
        // `ClipPolygon::coverage`, the same rule as `composite.wgsl`), the
        // software composite included: it does not integrate the polygon
        // over each pixel, so the area reference missed the turned corners
        // by up to 9 levels.
        let coverage = |polygon: clip::Polygon| {
            let planes = clip::half_planes(&polygon);
            move |x, y| clip::coverage(&planes, x, y)
        };
        let lower = coverage(nest_polygon(5, step, 120.0, (64.0, 64.0)));
        let upper = coverage(nest_polygon(6, step * 0.8, 120.0, (96.0, 90.0)));
        let mut out = Vec::with_capacity(160 * 160);
        for y in 0..160 {
            for x in 0..160 {
                let (lo, hi) = opaque_over(space, 255, lower(x, y), 0);
                let texels = into_transparent(space, 255, upper(x, y));
                out.push(
                    (lo..=hi)
                        .flat_map(|under| {
                            texels
                                .iter()
                                .map(move |&(k, a)| composite(space, k, a, 0.7, under))
                        })
                        .fold((u8::MAX, u8::MIN), |(a, b), (c, d)| (a.min(c), b.max(d))),
                );
            }
        }
        out
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn rounded_gpu_genie_rejects_clicks_in_clipped_corners_flat_and_3d() {
        use iced_texture_cache::{Genie, GenieShape};

        let far_px = Genie::new(0.5, GenieShape::default()).far_edge() * 200.0;
        let far_y = (far_px - 12.0).floor();
        for in_3d in [false, true] {
            let (shot, clicks) = run_rounded_genie_click_scene(
                headless_wgpu(),
                in_3d,
                &[
                    Point::new(2.5, 2.5),
                    Point::new(12.5, 40.5),
                    Point::new(12.5, far_y + 0.5),
                ],
            );
            let pixel = |x: usize, y: usize| {
                let i = (y * 200 + x) * 4;
                [shot[i], shot[i + 1], shot[i + 2]]
            };
            assert_eq!(pixel(2, 2), [255, 255, 255], "in_3d={in_3d}");
            let neck = pixel(12, 40);
            assert!(neck[0] > 200 && neck[1] < 50 && neck[2] < 50, "{neck:?}");
            let near_far = pixel(12, far_y as usize);
            assert!(
                near_far[0] > 200 && near_far[1] < 50 && near_far[2] < 50,
                "{near_far:?}"
            );
            assert_eq!(clicks, [false, true, true], "in_3d={in_3d}");
        }
    }

    /// Issue #4: a rounded group (`40×40`, radius `20`) containing an
    /// overflowing `40×40` button translated by `(30, 30)` must clip both paint
    /// and pointer hit-testing to the parent's `40×40` circle on WGPU.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn rounded_group_clips_overflowing_button_paint_and_clicks_on_gpu() {
        assert_rounded_group_clips_overflowing_button(headless_wgpu);
    }
}

#[test]
fn flat_rounded_layer_rejects_clicks_and_hover_in_clipped_corners() {
    #[derive(Debug, Clone, Copy, PartialEq)]
    enum Msg {
        Pressed,
    }

    let size = Size::new(40.0, 40.0);
    let mut renderer = headless_tiny_skia();
    let now = Instant::now() + Duration::from_millis(16);

    let root: iced_texture_cache::Element<'static, Msg> = layer(
        button(space())
            .width(40.0)
            .height(40.0)
            .style(|_, _| button::Style {
                background: Some(Color::from_rgb8(220, 20, 20).into()),
                ..button::Style::default()
            })
            .on_press(Msg::Pressed),
    )
    .border_radius(20.0)
    .into();

    let mut ui: UserInterface<'_, Msg, iced::Theme, Renderer> =
        UserInterface::build(root, size, user_interface::Cache::default(), &mut renderer);
    let _ = ui.update(
        &[Event::Window(window::Event::RedrawRequested(now))],
        mouse::Cursor::Unavailable,
        &mut renderer,
        &mut clipboard::Null,
        &mut Vec::new(),
    );
    renderer.reset(Rectangle::with_size(size));
    ui.draw(
        &mut renderer,
        &iced::Theme::Light,
        &renderer::Style {
            text_color: Color::BLACK,
        },
        mouse::Cursor::Unavailable,
    );
    let shot = renderer.screenshot(Size::new(40, 40), 1.0, Color::WHITE);
    let pixel = |x: usize, y: usize| {
        let i = (y * 40 + x) * 4;
        [shot[i], shot[i + 1], shot[i + 2]]
    };
    assert_eq!(pixel(2, 2), [255, 255, 255]);
    let centre = pixel(20, 20);
    assert!(
        centre[0] > 200 && centre[1] < 50 && centre[2] < 50,
        "{centre:?}"
    );

    // 2. Hover at (2, 2) is rejected; hover at (20, 20) hits the button.
    let corner = Point::new(2.0, 2.0);
    let middle = Point::new(20.0, 20.0);
    let hover = |ui: &mut UserInterface<'_, Msg, iced::Theme, Renderer>,
                 renderer: &mut Renderer,
                 point: Point| {
        let mut msgs = Vec::new();
        let (state, _) = ui.update(
            &[Event::Mouse(mouse::Event::CursorMoved { position: point })],
            mouse::Cursor::Available(point),
            renderer,
            &mut clipboard::Null,
            &mut msgs,
        );
        match state {
            user_interface::State::Updated {
                mouse_interaction, ..
            } => mouse_interaction,
            user_interface::State::Outdated => panic!("expected updated UI state"),
        }
    };
    assert_eq!(
        hover(&mut ui, &mut renderer, corner),
        mouse::Interaction::None
    );
    assert_eq!(
        hover(&mut ui, &mut renderer, middle),
        mouse::Interaction::Pointer
    );

    // 3. Clicking at (2, 2) does NOT publish Pressed; clicking at (20, 20) DOES.
    let click = |ui: &mut UserInterface<'_, Msg, iced::Theme, Renderer>,
                 renderer: &mut Renderer,
                 point: Point| {
        let mut msgs = Vec::new();
        let _ = ui.update(
            &[
                Event::Mouse(mouse::Event::CursorMoved { position: point }),
                Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left)),
                Event::Mouse(mouse::Event::ButtonReleased(mouse::Button::Left)),
            ],
            mouse::Cursor::Available(point),
            renderer,
            &mut clipboard::Null,
            &mut msgs,
        );
        msgs
    };
    assert_eq!(
        click(&mut ui, &mut renderer, corner),
        Vec::<Msg>::new(),
        "clicking inside a clipped corner must not publish Pressed"
    );
    assert_eq!(click(&mut ui, &mut renderer, middle), vec![Msg::Pressed]);
}

#[test]
fn flat_rounded_layer_preserves_active_drag_capture_through_clipped_corners() {
    #[derive(Debug, Clone, Copy, PartialEq)]
    enum Msg {
        Dragged(f32),
    }

    let size = Size::new(40.0, 40.0);
    let corner = Point::new(2.0, 2.0);
    let middle = Point::new(20.0, 20.0);
    let mut renderer = headless_tiny_skia();
    let mut drag_ui: UserInterface<'_, Msg, iced::Theme, Renderer> = UserInterface::build(
        layer(
            slider(0.0..=100.0, 50.0, Msg::Dragged)
                .width(40.0)
                .height(40.0),
        )
        .border_radius(20.0),
        size,
        user_interface::Cache::default(),
        &mut renderer,
    );

    // Press outside the rounded corner is rejected.
    let mut drag_messages = Vec::new();
    let _ = drag_ui.update(
        &[
            Event::Mouse(mouse::Event::CursorMoved { position: corner }),
            Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left)),
            Event::Mouse(mouse::Event::ButtonReleased(mouse::Button::Left)),
        ],
        mouse::Cursor::Available(corner),
        &mut renderer,
        &mut clipboard::Null,
        &mut drag_messages,
    );
    assert!(
        drag_messages.is_empty(),
        "pressing a slider in a clipped corner must be rejected, got {drag_messages:?}"
    );

    // Press inside at (20, 20), then drag into the clipped corner (2, 2).
    let _ = drag_ui.update(
        &[
            Event::Mouse(mouse::Event::CursorMoved { position: middle }),
            Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left)),
        ],
        mouse::Cursor::Available(middle),
        &mut renderer,
        &mut clipboard::Null,
        &mut drag_messages,
    );
    drag_messages.clear();
    let _ = drag_ui.update(
        &[Event::Mouse(mouse::Event::CursorMoved { position: corner })],
        mouse::Cursor::Available(corner),
        &mut renderer,
        &mut clipboard::Null,
        &mut drag_messages,
    );
    assert!(
        drag_messages
            .iter()
            .any(|msg| matches!(msg, Msg::Dragged(v) if *v < 20.0)),
        "dragging from inside the rounded shape out into a clipped corner must stay captured, got {drag_messages:?}"
    );
    let _ = drag_ui.update(
        &[Event::Mouse(mouse::Event::ButtonReleased(
            mouse::Button::Left,
        ))],
        mouse::Cursor::Available(corner),
        &mut renderer,
        &mut clipboard::Null,
        &mut drag_messages,
    );
}

fn run_rounded_genie_click_scene(
    mut renderer: Renderer,
    in_3d: bool,
    probes: &[Point],
) -> (Vec<u8>, Vec<bool>) {
    use iced_texture_cache::GenieShape;
    use iced_texture_cache::transform::scene::TransformStyle;

    #[derive(Debug, Clone, Copy, PartialEq)]
    enum Msg {
        Pressed,
    }

    let size = Size::new(200.0, 200.0);
    let now = Instant::now() + Duration::from_millis(16);
    let genie_layer = layer(
        button(space())
            .width(size.width)
            .height(size.height)
            .style(|_, _| button::Style {
                background: Some(Color::from_rgb8(220, 20, 20).into()),
                ..button::Style::default()
            })
            .on_press(Msg::Pressed),
    )
    .border_radius(40.0)
    .genie(0.5, GenieShape::default());

    let root: iced_texture_cache::Element<'static, Msg> = if in_3d {
        layer(genie_layer)
            .transform_style(TransformStyle::Preserve3d)
            .into()
    } else {
        genie_layer.into()
    };

    let mut ui: UserInterface<'_, Msg, iced::Theme, Renderer> =
        UserInterface::build(root, size, user_interface::Cache::default(), &mut renderer);
    let _ = ui.update(
        &[Event::Window(window::Event::RedrawRequested(now))],
        mouse::Cursor::Unavailable,
        &mut renderer,
        &mut clipboard::Null,
        &mut Vec::new(),
    );
    renderer.reset(Rectangle::with_size(size));
    ui.draw(
        &mut renderer,
        &iced::Theme::Light,
        &renderer::Style {
            text_color: Color::BLACK,
        },
        mouse::Cursor::Unavailable,
    );
    let shot = renderer.screenshot(Size::new(200, 200), 1.0, Color::WHITE);
    let clicks = probes
        .iter()
        .map(|&point| {
            let mut msgs = Vec::new();
            let _ = ui.update(
                &[
                    Event::Mouse(mouse::Event::CursorMoved { position: point }),
                    Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left)),
                    Event::Mouse(mouse::Event::ButtonReleased(mouse::Button::Left)),
                ],
                mouse::Cursor::Available(point),
                &mut renderer,
                &mut clipboard::Null,
                &mut msgs,
            );
            msgs == [Msg::Pressed]
        })
        .collect();
    (shot, clicks)
}

#[test]
fn rounded_tiny_skia_genie_matches_affine_source_space_clip_flat_and_3d() {
    for in_3d in [false, true] {
        let (shot, clicks) = run_rounded_genie_click_scene(
            headless_tiny_skia(),
            in_3d,
            &[
                Point::new(2.5, 2.5),
                Point::new(50.5, 50.5),
                Point::new(12.5, 150.5),
            ],
        );
        let pixel = |x: usize, y: usize| {
            let i = (y * 200 + x) * 4;
            [shot[i], shot[i + 1], shot[i + 2]]
        };
        assert_eq!(pixel(2, 2), [255, 255, 255], "in_3d={in_3d}");
        let centre = pixel(50, 50);
        assert!(
            centre[0] > 200 && centre[1] < 50 && centre[2] < 50,
            "{centre:?}"
        );
        assert_eq!(pixel(12, 150), [255, 255, 255], "in_3d={in_3d}");
        assert_eq!(clicks, [false, true, false], "in_3d={in_3d}");
    }
}

fn assert_rounded_group_clips_overflowing_button(make: impl Fn() -> Renderer) {
    use iced_texture_cache::transform::scene::TransformStyle;

    #[derive(Debug, Clone, Copy, PartialEq)]
    enum Msg {
        Pressed,
    }

    let size = Size::new(80.0, 80.0);
    for in_3d in [false, true] {
        let mut renderer = make();
        let now = Instant::now() + Duration::from_millis(16);
        let child_btn = layer(
            button(space())
                .width(40.0)
                .height(40.0)
                .style(|_, _| button::Style {
                    background: Some(Color::from_rgb8(220, 20, 20).into()),
                    ..button::Style::default()
                })
                .on_press(Msg::Pressed),
        )
        .transform(TransformList::new().translate(30.0, 30.0));

        let rounded_parent =
            layer(container(child_btn).width(40.0).height(40.0)).border_radius(20.0);

        let root: iced_texture_cache::Element<'static, Msg> = if in_3d {
            layer(rounded_parent)
                .transform_style(TransformStyle::Preserve3d)
                .into()
        } else {
            rounded_parent.into()
        };

        let mut ui: UserInterface<'_, Msg, iced::Theme, Renderer> =
            UserInterface::build(root, size, user_interface::Cache::default(), &mut renderer);
        let _ = ui.update(
            &[Event::Window(window::Event::RedrawRequested(now))],
            mouse::Cursor::Unavailable,
            &mut renderer,
            &mut clipboard::Null,
            &mut Vec::new(),
        );
        renderer.reset(Rectangle::with_size(size));
        ui.draw(
            &mut renderer,
            &iced::Theme::Light,
            &renderer::Style {
                text_color: Color::BLACK,
            },
            mouse::Cursor::Unavailable,
        );
        let shot = renderer.screenshot(Size::new(80, 80), 1.0, Color::WHITE);
        let pixel = |x: usize, y: usize| {
            let i = (y * 80 + x) * 4;
            [shot[i], shot[i + 1], shot[i + 2]]
        };

        // Zero red pixels anywhere strictly outside the 40×40 circle (including (50, 50)).
        let mut outside_painted = 0usize;
        for y in 0..80_usize {
            for x in 0..80_usize {
                let dx = x as f32 + 0.5 - 20.0;
                let dy = y as f32 + 0.5 - 20.0;
                if dx * dx + dy * dy > 21.5 * 21.5 && pixel(x, y) != [255, 255, 255] {
                    outside_painted += 1;
                }
            }
        }
        assert_eq!(
            outside_painted,
            0,
            "in_3d={in_3d}: rounded parent must not paint overflowing child outside its 40×40 circle (pixel(50,50)={:?})",
            pixel(50, 50)
        );
        assert_eq!(pixel(50, 50), [255, 255, 255], "in_3d={in_3d}");

        // Visible intersection at (32, 32) lies inside both [30,70]^2 and the circle (dist=16.97 < 20).
        let overlap = pixel(32, 32);
        assert!(
            overlap[0] > 200 && overlap[1] < 50 && overlap[2] < 50,
            "in_3d={in_3d}: visible overlap at (32,32) must be painted red, got {overlap:?}"
        );

        let mut click = |point: Point| -> Vec<Msg> {
            let mut msgs = Vec::new();
            let _ = ui.update(
                &[
                    Event::Mouse(mouse::Event::CursorMoved { position: point }),
                    Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left)),
                    Event::Mouse(mouse::Event::ButtonReleased(mouse::Button::Left)),
                ],
                mouse::Cursor::Available(point),
                &mut renderer,
                &mut clipboard::Null,
                &mut msgs,
            );
            msgs
        };
        assert_eq!(
            click(Point::new(50.5, 50.5)),
            Vec::<Msg>::new(),
            "in_3d={in_3d}: click at (50,50) outside rounded parent must not press button"
        );
        assert_eq!(
            click(Point::new(32.5, 32.5)),
            vec![Msg::Pressed],
            "in_3d={in_3d}: click inside visible overlap (32,32) must press button"
        );
    }
}

#[test]
fn rounded_group_clips_overflowing_button_paint_and_clicks_on_cpu() {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            iced_texture_cache::testing::force_tiles(false);
        }
    }
    assert_rounded_group_clips_overflowing_button(headless_tiny_skia);
    let _reset = Reset;
    iced_texture_cache::testing::force_tiles(true);
    assert_rounded_group_clips_overflowing_button(headless_tiny_skia);
}

#[test]
#[allow(clippy::too_many_lines)]
fn scroll_offset_updates_3d_ordering_and_hit_testing() {
    use iced_texture_cache::transform::TransformOrigin;
    use iced_texture_cache::transform::scene::TransformStyle;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Msg {
        Red,
        Blue,
    }

    let size = Size::new(120.0, 120.0);
    let red = Color::from_rgb(1.0, 0.0, 0.0);
    let blue = Color::from_rgb(0.0, 0.0, 1.0);

    let view = || -> iced_texture_cache::Element<'static, Msg> {
        let card =
            |colour: Color, msg: Msg, angle: f32| -> iced_texture_cache::Element<'static, Msg> {
                layer(
                    button(space().width(80.0).height(80.0))
                        .width(80.0)
                        .height(80.0)
                        .padding(0)
                        .style(move |_, _| button::Style {
                            background: Some(colour.into()),
                            ..button::Style::default()
                        })
                        .on_press(msg),
                )
                .transform(TransformList::new().rotate_y(Degrees(angle)))
                .transform_origin(TransformOrigin::CENTER)
                .into()
            };
        let crossing = stack![card(red, Msg::Red, 45.0), card(blue, Msg::Blue, -45.0),];
        // Placed at y = 120..200 inside a 320 px tall scrollable clipped to
        // 100 px height: initially outside the clip!
        let tall_content = container(crossing)
            .padding(Padding {
                top: 120.0,
                left: 20.0,
                right: 20.0,
                bottom: 120.0,
            })
            .width(120.0);
        let hidden = || scrollable::Scrollbar::new().width(0).scroller_width(0);
        let scroller = scrollable(tall_content)
            .direction(scrollable::Direction::Vertical(hidden()))
            .width(120.0)
            .height(100.0);
        layer(scroller)
            .transform_style(TransformStyle::Preserve3d)
            .into()
    };

    let mut renderer = headless_tiny_skia();
    let mut cache = user_interface::Cache::default();
    let mut now = Instant::now();

    let mut render_and_click =
        |wheel_dy: Option<f32>, clicks: &[Point]| -> (Vec<u8>, Vec<Vec<Msg>>) {
            now += Duration::from_millis(16);
            let mut ui: UserInterface<'_, Msg, iced::Theme, Renderer> =
                UserInterface::build(view(), size, std::mem::take(&mut cache), &mut renderer);
            let mut events = vec![Event::Window(window::Event::RedrawRequested(now))];
            let cursor = if let Some(dy) = wheel_dy {
                events.push(Event::Mouse(mouse::Event::WheelScrolled {
                    delta: mouse::ScrollDelta::Pixels { x: 0.0, y: dy },
                }));
                mouse::Cursor::Available(Point::new(5.0, 5.0))
            } else {
                mouse::Cursor::Unavailable
            };
            let _ = ui.update(
                &events,
                cursor,
                &mut renderer,
                &mut clipboard::Null,
                &mut Vec::new(),
            );
            renderer.reset(Rectangle::with_size(size));
            ui.draw(
                &mut renderer,
                &iced::Theme::Light,
                &renderer::Style {
                    text_color: Color::BLACK,
                },
                mouse::Cursor::Unavailable,
            );
            let pixels = renderer.screenshot(
                Size::new(size.width as u32, size.height as u32),
                1.0,
                Color::WHITE,
            );
            let mut results = Vec::with_capacity(clicks.len());
            for &point in clicks {
                let mut msgs = Vec::new();
                let _ = ui.update(
                    &[
                        Event::Mouse(mouse::Event::CursorMoved { position: point }),
                        Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left)),
                        Event::Mouse(mouse::Event::ButtonReleased(mouse::Button::Left)),
                    ],
                    mouse::Cursor::Available(point),
                    &mut renderer,
                    &mut clipboard::Null,
                    &mut msgs,
                );
                results.push(msgs);
            }
            cache = ui.into_cache();
            (pixels, results)
        };

    let px = |buf: &[u8], x: u32, y: u32| -> [u8; 3] {
        let i = (y as usize * size.width as usize + x as usize) * 4;
        [buf[i], buf[i + 1], buf[i + 2]]
    };

    // Frame 1: initial build at scroll_y = 0, then scroll down by 110 px
    // (negative wheel delta) so the crossing pair lands at y = 10..90,
    // strictly INSIDE the 0..100 clip.
    let _ = render_and_click(None, &[]);
    let (scrolled_in, hits_in) = render_and_click(
        Some(-110.0),
        &[Point::new(40.5, 50.5), Point::new(80.5, 50.5)],
    );
    let left_in = px(&scrolled_in, 40, 50);
    let right_in = px(&scrolled_in, 80, 50);
    assert_ne!(
        left_in[0] > 200,
        right_in[0] > 200,
        "scrolled INTO clip (y=10..90) must keep 3D crossing order: left={left_in:?}, right={right_in:?}"
    );
    assert!(
        (left_in[0] > 200 && right_in[2] > 200) || (left_in[2] > 200 && right_in[0] > 200),
        "scrolled INTO clip must show red on one half and blue on the other: left={left_in:?}, right={right_in:?}"
    );
    let expected_left_msg = if left_in[0] > 200 {
        Msg::Red
    } else {
        Msg::Blue
    };
    let expected_right_msg = if right_in[0] > 200 {
        Msg::Red
    } else {
        Msg::Blue
    };
    assert_eq!(
        hits_in,
        vec![vec![expected_left_msg], vec![expected_right_msg]],
        "hit-testing must agree with 3D depth ordering when scrolled inside clip"
    );

    // Now scroll back UP by 50 px (to scroll_y = 60) so the crossing pair
    // lands at y = 60..140, straddling the clip's bottom edge (y = 100):
    // it must be flattened into flat paint order (blue completely over red)
    // in BOTH paint and hit-test.
    let (straddling, hits_straddling) = render_and_click(
        Some(50.0),
        &[Point::new(40.5, 80.5), Point::new(80.5, 80.5)],
    );
    let left_flat = px(&straddling, 40, 80);
    let right_flat = px(&straddling, 80, 80);
    assert!(
        left_flat[2] > 200 && left_flat[0] < 30 && right_flat[2] > 200 && right_flat[0] < 30,
        "straddling clip edge (y=60..140 vs 0..100) must flatten to blue on both halves: left={left_flat:?}, right={right_flat:?}"
    );
    assert_eq!(
        hits_straddling,
        vec![vec![Msg::Blue], vec![Msg::Blue]],
        "hit-testing must agree with flattened paint order when straddling clip edge"
    );
}
