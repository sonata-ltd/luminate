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

mod digest;
// `tests/space` (D62's references), named apart from iced's `space` widget.
#[path = "space/mod.rs"]
mod model;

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

/// The largest difference of two frames' bytes, and how many differ.
fn differ(a: &[u8], b: &[u8]) -> (u8, usize) {
    a.iter().zip(b).fold((0, 0), |(most, count), (x, y)| {
        let d = x.abs_diff(*y);
        (most.max(d), count + usize::from(d > 0))
    })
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
        iced_texture_cache::testing::gpu_permit::weighted(GPU_MIB, 288, || {
            iced_test::futures::futures::executor::block_on(<Renderer as Headless>::new(
                iced::Font::DEFAULT,
                iced::Pixels(16.0),
                Some("wgpu"),
            ))
        })
        .expect("a GPU adapter is available")
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn deep_clips_are_exact() {
        let _ = assert_deep_clips_are_exact(headless_wgpu, ClipPath::CompositionRun);
    }

    /// Clip storage past the device's limit: a frame with more planes than
    /// one storage holds (simulated: 64 planes in a buffer, one row of
    /// 1 024 in a texture; the `many` case has thousands) is split across
    /// storages, every composite bound to the one holding its planes, and
    /// clips as the geometry says — never a validation error.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn clips_past_the_storage_limit_split() {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                iced_texture_cache::testing::simulate_clip_plane_limit(None);
                iced_texture_cache::testing::force_clip_texture(false);
                iced_texture_cache::testing::simulate_clip_mask_tile(None);
            }
        }
        let _reset = Reset;
        let unlimited = assert_deep_clips_are_exact(headless_wgpu, ClipPath::PlaneStorage);
        for (texture, limit) in [(false, 64), (true, 1024)] {
            iced_texture_cache::testing::force_clip_texture(texture);
            iced_texture_cache::testing::simulate_clip_plane_limit(Some(limit));
            let pages = iced_texture_cache::testing::clip_pages();
            let limited = assert_deep_clips_are_exact(headless_wgpu, ClipPath::PlaneStorage);
            assert!(
                iced_texture_cache::testing::clip_pages() > pages,
                "texture {texture}: the frame took more than one page"
            );
            for (case, (a, b)) in CASES.iter().zip(unlimited.iter().zip(&limited)) {
                assert!(
                    a == b,
                    "{} (texture {texture}): split clips draw differently",
                    case.name
                );
            }
        }
        // Every case again with one clip's planes past a whole page (8: a
        // five-deep nest has 20): drawn from a coverage mask, the same as
        // with the planes, in one tile and in tiles of 16 texels. (A store
        // in a texture holds a row of 1 024 planes at least, so the buffer
        // is the store simulated this small.)
        for (texture, tile) in [(false, None), (false, Some(16))] {
            iced_texture_cache::testing::force_clip_texture(texture);
            iced_texture_cache::testing::simulate_clip_plane_limit(Some(8));
            iced_texture_cache::testing::simulate_clip_mask_tile(tile);
            let made = iced_texture_cache::testing::clip_masks_made();
            let masked = assert_deep_clips_are_exact(headless_wgpu, ClipPath::PlaneStorage);
            assert!(
                iced_texture_cache::testing::clip_masks_made() > made,
                "the masks were made"
            );
            for (case, (a, b)) in CASES.iter().zip(unlimited.iter().zip(&masked)) {
                let (most, count) = differ(a, b);
                eprintln!(
                    "{} (tile {tile:?}): mask against planes: max {most}, {count} bytes",
                    case.name
                );
                assert!(
                    most <= 1,
                    "{} (texture {texture}, tile {tile:?}): mask against planes {most}, {count} bytes",
                    case.name
                );
            }
        }
        iced_texture_cache::testing::simulate_clip_mask_tile(None);
    }

    /// Overlapping clipped composites (two nests, one over the other, the
    /// upper at 0.7) and moving clips (the nest turned further each
    /// frame). An 8-plane store forces tiled masks. Check their reuse at
    /// rest, their replacement on movement, and all three renderings
    /// against the geometry in each backend's blending space.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn masked_clips_overlap_and_move_as_planes_do() {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                iced_texture_cache::testing::simulate_clip_plane_limit(None);
                iced_texture_cache::testing::simulate_clip_mask_tile(None);
            }
        }
        let _reset = Reset;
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
        let run = |renderer: fn() -> Renderer, limited: bool| -> Vec<Vec<u8>> {
            use iced_texture_cache::testing::clip_masks_made;
            iced_texture_cache::testing::simulate_clip_plane_limit(limited.then_some(8));
            iced_texture_cache::testing::simulate_clip_mask_tile(limited.then_some(48));
            let mut window = Window::new(renderer(), size);
            (0..4)
                .map(|frame| {
                    let step = 12.0 + 4.5 * frame as f32;
                    let before = clip_masks_made();
                    let shot = window.frame(overlapping(step));
                    let made = clip_masks_made();
                    if limited {
                        assert!(made > before, "frame {frame}: changed clips need new masks");
                        assert!(
                            window.frame(overlapping(step)) == shot,
                            "frame {frame}: unchanged clips drew differently"
                        );
                        assert_eq!(
                            clip_masks_made(),
                            made,
                            "frame {frame}: unchanged masks were rebuilt"
                        );
                    } else {
                        assert_eq!(made, before, "frame {frame}: unlimited clips used a mask");
                    }
                    shot
                })
                .collect()
        };
        let planes = run(headless_wgpu, false);
        let masked = run(headless_wgpu, true);
        let cpu = run(headless_tiny_skia, false);
        for frame in 0..4 {
            let (most, count) = differ(&planes[frame], &masked[frame]);
            assert!(
                most <= 1,
                "frame {frame}: mask against planes {most}, {count} bytes"
            );
            let step = 12.0 + 4.5 * frame as f32;
            let gpu_want = overlapping_expected(Space::Linear, step);
            let cpu_want = overlapping_expected(Space::Encoded, step);
            for (path, shot, want) in [
                ("planes", &planes[frame], &gpu_want),
                ("masks", &masked[frame], &gpu_want),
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

    /// The bytes each pixel of `masked_clips_overlap_and_move_as_planes_do`'s
    /// scene may hold in `space`: over black, the lower nest's white at its
    /// clip's coverage; over that, the upper nest's white at its coverage
    /// stored in the group's transparent surface (`space::into_transparent`),
    /// composited at 0.7.
    fn overlapping_expected(space: Space, step: f32) -> Vec<(u8, u8)> {
        // Separate GPU composites multiply plane ramps. The software
        // composite integrates the polygon over each pixel.
        let coverage = |polygon: clip::Polygon| {
            let planes = clip::half_planes(&polygon);
            move |x, y| match space {
                Space::Linear => clip::coverage(&planes, x, y),
                Space::Encoded => clip::area(&polygon, x, y),
            }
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

    /// Clips kept in a texture — the path of a device without storage
    /// buffers, WebGL2 — draw the same bytes as clips kept in a storage
    /// buffer: anti-aliased edges and group opacity included. Byte for
    /// byte, as both read the same `f32`s and multiply them in one order.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn clips_in_a_texture_draw_as_clips_in_a_buffer() {
        let in_buffer = assert_deep_clips_are_exact(headless_wgpu, ClipPath::PlaneStorage);
        let allocations = iced_texture_cache::testing::clip_storage_allocations();
        let in_texture = {
            // Reset even if the frames fail, for the tests after.
            struct Forced;
            impl Drop for Forced {
                fn drop(&mut self) {
                    iced_texture_cache::testing::force_clip_texture(false);
                }
            }
            let _forced = Forced;
            iced_texture_cache::testing::force_clip_texture(true);
            assert_deep_clips_are_exact(headless_wgpu, ClipPath::PlaneStorage)
        };
        // A new pipeline per renderer, and storage grown for the many.
        assert!(
            iced_texture_cache::testing::clip_storage_allocations()
                > allocations + CASES.len() as u64,
            "the texture path grew its storage"
        );
        for (case, (a, b)) in CASES.iter().zip(in_buffer.iter().zip(&in_texture)) {
            assert!(
                a == b,
                "{}: a texture and a buffer draw differently",
                case.name
            );
        }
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
