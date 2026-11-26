//! Deep clips: nests of turned clips of any depth clip exactly as the
//! geometry says, on every backend, frame after frame.
//!
//! A nest is `n` layers about one centre, each turned `step` from its
//! parent and clipping its content to a square just inside its box: the
//! member at its heart is cut by `n` squares turned `step`, `2·step`, …
//! `n·step`, a polygon of up to `4n` edges — five squares at 18°, ten at
//! 9°, past the 16 vertices a clip used to keep. The expected frame is
//! computed here from those squares alone: their intersection, in `f64`,
//! and each device pixel covered by the product, over its edges, of
//! `clamp(0.5 + d, 0, 1)` (`d` the pixel centre's signed distance to the
//! edge), the rule `clip.rs` states. The member is white, larger than
//! every square, over black.
//!
//! The counters and settings are the drawing thread's (see `testing`), so
//! the tests run in parallel.
#![cfg(all(feature = "tiny-skia", feature = "canvas"))]

mod digest;

use std::time::Duration;

use iced::advanced::Renderer as _;
use iced::advanced::clipboard;
use iced::advanced::renderer::{self, Headless};
use iced::time::Instant;
use iced::widget::space;
use iced::{Color, Degrees, Event, Padding, Rectangle, Size, mouse, window};
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::stack;
use iced_texture_cache::testing::{clip_allocations, exact_sampling, headless_tiny_skia};
use iced_texture_cache::transform::TransformList;
use iced_texture_cache::{Renderer, layer};
use iced_texture_cache::{container, scrollable};

/// Tests here whose GPU renderer is expected to use more than the file's
/// default video memory (`headless_wgpu`): none.
const GPU_MIB: &[(&str, u64)] = &[];

type El<'a> = iced_texture_cache::Element<'a, ()>;

fn set_up() {
    exact_sampling(true);
}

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
        let hidden = || {
            scrollable::Scrollbar::new()
                .with_width(0)
                .with_scroller_width(0)
        };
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
    let grid =
        iced_texture_cache::column((0..rows).map(|_| {
            iced_texture_cache::row((0..columns).map(|_| nest(depth, step, side))).into()
        }));
    let width = columns as f32 * side;
    let height = rows as f32 * side;
    let content: El<'static> = stack![solid(Color::BLACK, width, height), grid].into();
    if opacity < 1.0 {
        layer(content).opacity(opacity).into()
    } else {
        content
    }
}

/// The intersection of convex polygons `a` and `b` (Sutherland–Hodgman,
/// clockwise on screen), in `f64`.
#[allow(clippy::many_single_char_names)] // points and edges of polygons
fn cut(a: &[(f64, f64)], b: &[(f64, f64)]) -> Vec<(f64, f64)> {
    let mut out = a.to_vec();
    for i in 0..b.len() {
        let (p, q) = (b[i], b[(i + 1) % b.len()]);
        let side = |r: (f64, f64)| (q.0 - p.0) * (r.1 - p.1) - (q.1 - p.1) * (r.0 - p.0);
        let input = std::mem::take(&mut out);
        for j in 0..input.len() {
            let (r, t) = (input[j], input[(j + 1) % input.len()]);
            let (sr, st) = (side(r), side(t));
            if sr >= 0.0 {
                out.push(r);
            }
            if (sr >= 0.0) != (st >= 0.0) {
                let f = sr / (sr - st);
                out.push((r.0 + (t.0 - r.0) * f, r.1 + (t.1 - r.1) * f));
            }
        }
    }
    out
}

/// The expected red channel of every pixel of the grid: white covered by
/// each nest's clip, over black, the two at `opacity` over white. The clip
/// is the polygon the squares intersect to, computed here; a pixel is
/// covered by the product, over its edges, of `clamp(0.5 + d, 0, 1)`.
fn expected(
    columns: usize,
    rows: usize,
    depth: usize,
    step: f32,
    side: f32,
    opacity: f32,
) -> Vec<f64> {
    let (width, height) = (
        (columns as f32 * side) as usize,
        (rows as f32 * side) as usize,
    );
    // The polygon about the origin, as half-planes `(a, b, c)`.
    let mut polygon: Option<Vec<(f64, f64)>> = None;
    for k in 1..=depth {
        let half = f64::from(side) / 2.0 - k as f64;
        let angle = (f64::from(step) * k as f64).to_radians();
        let square: Vec<(f64, f64)> = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
            .iter()
            .map(|(u, v)| {
                let (u, v) = (u * half, v * half);
                (
                    u * angle.cos() - v * angle.sin(),
                    u * angle.sin() + v * angle.cos(),
                )
            })
            .collect();
        polygon = Some(match polygon {
            None => square,
            Some(polygon) => cut(&polygon, &square),
        });
    }
    let polygon = polygon.expect("a nest is at least one deep");
    let planes: Vec<(f64, f64, f64)> = (0..polygon.len())
        .filter_map(|i| {
            let (p, q) = (polygon[i], polygon[(i + 1) % polygon.len()]);
            let (dx, dy) = (q.0 - p.0, q.1 - p.1);
            let length = dx.hypot(dy);
            (length > 0.0).then(|| {
                let (a, b) = (-dy / length, dx / length);
                (a, b, -(a * p.0 + b * p.1))
            })
        })
        .collect();
    let mut out = vec![0.0; width * height];
    for y in 0..height {
        for x in 0..width {
            let (column, row) = (x / side as usize, y / side as usize);
            let centre = (
                (column as f64 + 0.5) * f64::from(side),
                (row as f64 + 0.5) * f64::from(side),
            );
            let p = (x as f64 + 0.5 - centre.0, y as f64 + 0.5 - centre.1);
            let covered: f64 = planes
                .iter()
                .map(|(a, b, c)| (0.5 + a * p.0 + b * p.1 + c).clamp(0.0, 1.0))
                .product();
            // The group (black and the member) at `opacity` over the
            // window's white.
            let opacity = f64::from(opacity);
            out[y * width + x] = 255.0 * covered * opacity + 255.0 * (1.0 - opacity);
        }
    }
    out
}

/// The largest difference of the red channel from `expected`, and where.
fn worst(shot: &[u8], expected: &[f64], width: usize) -> (f64, (usize, usize)) {
    let mut worst = (0.0, (0, 0));
    for (index, want) in expected.iter().enumerate() {
        let (x, y) = (index % width, index / width);
        let got = f64::from(shot[(y * width + x) * 4]);
        let off = (got - want).abs();
        if off > worst.0 {
            worst = (off, (x, y));
        }
    }
    worst
}

/// The largest difference of two frames' bytes, and how many differ.
fn differ(a: &[u8], b: &[u8]) -> (u8, usize) {
    a.iter().zip(b).fold((0, 0), |(most, count), (x, y)| {
        let d = x.abs_diff(*y);
        (most.max(d), count + usize::from(d > 0))
    })
}

/// What a frame may differ from the geometry by, in levels of 255: the
/// rounding of the result to eight bits (½), and of the rotations composed
/// in `f32` on the way to device pixels, which move an edge by well under a
/// hundredth of a pixel here (½ more). Measured: at most 1 on both
/// backends. The 16-vertex superset this replaced let up to 255 through at
/// a 20-gon's corners.
const TOLERANCE: f64 = 1.0;

/// [`TOLERANCE`] for a nest in a group at `opacity`: two eight-bit writes
/// instead of one — the group's surface, then its blend over the window —
/// and Vulkan only recommends that a write round to nearest: it may give
/// either integer next to the value (`convertFloatToUint`, "Fixed-Point
/// Data Conversions"). Intel's and llvmpipe's blends do not round to
/// nearest: a value that is an integer up to `f32` rounding comes out one
/// below it about half the time — iced's own quads at alpha ½ over white
/// do it, with nothing of this crate's in the way (measured: 127 of 256
/// grey levels one below on Intel, 64 on llvmpipe, none on NVIDIA). So the
/// blend may be off by under one level, the surface by under one scaled by
/// `opacity`, and the rotations by under a hundredth of a level. Measured
/// at ½: at most 1.21 on Intel and llvmpipe, under 0.9 on NVIDIA and
/// tiny-skia.
fn group_tolerance(opacity: f32) -> f64 {
    1.0 + f64::from(opacity) + 0.01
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

/// Every case, four frames each in one window: each frame within
/// [`TOLERANCE`] of the geometry, and the same as the first — the retained
/// scene (and the group's retained surface) survive; at rest, no clip is
/// allocated again. Returns the last frame of each case.
fn assert_deep_clips_are_exact(renderer: fn() -> Renderer) -> Vec<Vec<u8>> {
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
        let want = expected(columns, rows, depth, step, side, opacity);
        let mut window = Window::new(renderer(), size);
        let first = window.frame(scene(columns, rows, depth, step, side, opacity));
        let (off, at) = worst(&first, &want, size.width as usize);
        let tolerance = if opacity < 1.0 {
            group_tolerance(opacity)
        } else {
            TOLERANCE
        };
        assert!(
            off <= tolerance,
            "{name}: off the geometry by {off} at {at:?}"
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
    set_up();
    let _ = assert_deep_clips_are_exact(headless_tiny_skia);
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
        set_up();
        let _ = assert_deep_clips_are_exact(headless_wgpu);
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
        set_up();
        let _reset = Reset;
        let unlimited = assert_deep_clips_are_exact(headless_wgpu);
        for (texture, limit) in [(false, 64), (true, 1024)] {
            iced_texture_cache::testing::force_clip_texture(texture);
            iced_texture_cache::testing::simulate_clip_plane_limit(Some(limit));
            let pages = iced_texture_cache::testing::clip_pages();
            let limited = assert_deep_clips_are_exact(headless_wgpu);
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
            let masked = assert_deep_clips_are_exact(headless_wgpu);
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
    /// frame): drawn from coverage masks under an 8-plane store, as with
    /// the planes, frame after frame, and as on the CPU.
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
        set_up();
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
        let run = |renderer: Renderer, limited: bool| -> Vec<Vec<u8>> {
            iced_texture_cache::testing::simulate_clip_plane_limit(limited.then_some(8));
            iced_texture_cache::testing::simulate_clip_mask_tile(limited.then_some(48));
            let mut window = Window::new(renderer, size);
            (0..4)
                .map(|frame| window.frame(overlapping(12.0 + 4.5 * frame as f32)))
                .collect()
        };
        let planes = run(headless_wgpu(), false);
        let made = iced_texture_cache::testing::clip_masks_made();
        let masked = run(headless_wgpu(), true);
        assert!(
            iced_texture_cache::testing::clip_masks_made() > made,
            "the masks were made"
        );
        let cpu = run(headless_tiny_skia(), false);
        for frame in 0..4 {
            let (most, count) = differ(&planes[frame], &masked[frame]);
            assert!(
                most <= 1,
                "frame {frame}: mask against planes {most}, {count} bytes"
            );
            let (most, count) = differ(&cpu[frame], &masked[frame]);
            assert!(
                most <= 1,
                "frame {frame}: mask against the CPU {most}, {count} bytes"
            );
        }
        assert!(planes[0] != planes[3], "the clips moved");
    }

    /// Clips kept in a texture — the path of a device without storage
    /// buffers, WebGL2 — draw the same bytes as clips kept in a storage
    /// buffer: anti-aliased edges and group opacity included. Byte for
    /// byte, as both read the same `f32`s and multiply them in one order.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn clips_in_a_texture_draw_as_clips_in_a_buffer() {
        set_up();
        let in_buffer = assert_deep_clips_are_exact(headless_wgpu);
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
            assert_deep_clips_are_exact(headless_wgpu)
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
}
