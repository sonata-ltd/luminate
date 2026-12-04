//! D8 (item 4): previous-frame feedback (`Backdrop::of` reading a source
//! that holds the pane) through the changes a window goes through while it
//! runs — the source in tiles, the pane resized, the window resized, the
//! scale changed, the reader removed and added again, a source of a cycle
//! removed — and where it settles.
//!
//! The scene: a source `S`, an opaque colour `C` with a pane inside it whose
//! content is a translucent blue and whose backdrop is `S` itself (mirrored,
//! `brightness(0.5)`). Feedback reads `S` one frame late (D8's deliberate
//! delay), so each frame's pane is a function of the frame before's
//! picture.
//!
//! **The one-step reference**, composed in `f64` from the previous frame's
//! own pixels (the window's picture, which inside `S` is `S`): the pane
//! reads `S`'s snapshot (D19), `S` as the frame before completed it over
//! all of `S`'s extent then, wherever the pane lies now; its pixel is
//! `b + ½·(½·p)` for the pixel `p` shown there the frame before (`b` the
//! blue, premultiplied: the content over the brightened, opaque backdrop);
//! where it reads nothing (the window's first frame, or past `S`'s extent
//! the frame before), `b + ½·C`. Each step the
//! renderer may store in 8 bits (the capture, the filtered backdrop, the
//! group surface, `S`'s texture, the frame) rounds to either 8-bit value
//! around it, so the reference is an interval per channel, and every pixel
//! of the pane's interior (`MARGIN` from its edges: a carried picture is
//! resampled bilinearly at a scale change) must lie in it. Outside the pane,
//! `S` shows `C`. It shares nothing with the history, the capture or the
//! publication. Reading two frames back, the current frame, or a stale or
//! partly written picture each puts the first frames outside it.
//!
//! **Settling**: after the changes, the window draws until the feedback
//! stops asking for frames; that picture must equal, byte for byte, a
//! window that went through the same frames but publishes every capture
//! and never stops (`testing::feedback_never_same`), after 60 frames; and
//! three more frames stay unasked and unchanged.
#![cfg(feature = "tiny-skia")]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_lossless,
    clippy::many_single_char_names
)]

#[path = "space/mod.rs"]
mod blending;

use std::time::Duration;

use iced::advanced::Renderer as _;
use iced::advanced::clipboard;
use iced::advanced::renderer;
use iced::time::Instant;
use iced::widget::space;
use iced::{Color, Event, Rectangle, Size, mouse, window};
use iced_animate::filter::{Filter, FilterList};
use iced_animate::widget::shape;
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::effect::{Backdrop, BackdropEdge};
use iced_texture_cache::testing::{
    SnapshotTiling, feedback_never_same, force_tiles, headless_tiny_skia,
};
use iced_texture_cache::{
    FilterQuality, FrameTarget, Renderer, TextureCache, TextureRenderer as _, cached, container,
    layer, stack,
};

use blending::Space;

type El<'a> = iced_texture_cache::Element<'a, ()>;

/// `S`'s colour, the pane's (straight) and its alpha.
const C: [u8; 3] = [200, 150, 60];
const BLUE: [u8; 3] = [20, 60, 230];
const BLUE_ALPHA: f32 = 0.5;
/// Interior: physical pixels this far from the pane's edges.
const MARGIN: f64 = 3.0;

/// One frame's state.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Shape {
    /// The window, logical.
    window: (f32, f32),
    scale: f32,
    /// `S`'s size, and the pane's rectangle in `S`.
    source: (f32, f32),
    pane: Option<[f32; 4]>,
}

/// Where `S` lies in the window.
const AT: (f32, f32) = (6.0, 5.0);

fn colour(rgb: [u8; 3], alpha: f32) -> Color {
    let mut c = Color::from_rgb8(rgb[0], rgb[1], rgb[2]);
    c.a = alpha;
    c
}

fn block(width: f32, height: f32, color: Color) -> El<'static> {
    shape().width(width).height(height).fill(color).into()
}

fn at(x: f32, y: f32, content: impl Into<El<'static>>) -> El<'static> {
    container(content)
        .padding(iced::Padding {
            top: y,
            left: x,
            right: 0.0,
            bottom: 0.0,
        })
        .into()
}

/// A pane reading `reads` (mirrored, `brightness(0.5)`).
fn pane(reads: &TextureCache, width: f32, height: f32) -> El<'static> {
    layer(block(width, height, colour(BLUE, BLUE_ALPHA)))
        .backdrop_filter(FilterList::new([Filter::Brightness(0.5)]))
        .backdrop(Backdrop::of(reads.clone()).with_edge(BackdropEdge::Mirror))
        .filter_quality(FilterQuality::Bilinear)
        .into()
}

/// `S` holding a pane that reads `reads`.
fn source(cache: &TextureCache, reads: &TextureCache, shape: &Shape) -> El<'static> {
    let (w, h) = shape.source;
    let mut children = vec![
        space().width(w).height(h).into(),
        block(w, h, colour(C, 1.0)),
    ];
    if let Some([x, y, pw, ph]) = shape.pane {
        children.push(at(x, y, pane(reads, pw, ph)));
    }
    cached(cache.clone(), stack(children))
        .filter_quality(FilterQuality::Bilinear)
        .into()
}

/// A window drawn frame by frame, each frame begun for its target.
struct Window {
    renderer: Renderer,
    cache: Option<user_interface::Cache>,
    now: Instant,
    /// Whether the last frame's update asked for another.
    asked: bool,
}

impl Window {
    fn new(renderer: Renderer) -> Self {
        Self {
            renderer,
            cache: Some(user_interface::Cache::default()),
            now: Instant::now(),
            asked: false,
        }
    }

    fn frame(&mut self, root: El<'_>, size: (f32, f32), scale: f32) -> Vec<u8> {
        self.frame_with_hook(root, size, scale, |_| {})
    }

    /// Begins a frame and invokes `before_draw` after the previous frame's
    /// publication boundary, before this frame can update or draw the source.
    /// Feedback diagnostics use this to inspect the actual old native version.
    fn frame_with_hook(
        &mut self,
        root: El<'_>,
        size: (f32, f32),
        scale: f32,
        before_draw: impl FnOnce(&mut Renderer),
    ) -> Vec<u8> {
        self.now += Duration::from_millis(16);
        let size = Size::new(size.0, size.1);
        let physical = Size::new(
            (size.width * scale).round() as u32,
            (size.height * scale).round() as u32,
        );
        let target = FrameTarget::new(physical, scale).expect("valid");
        self.renderer.begin_frame(target).expect("not recording");
        before_draw(&mut self.renderer);
        let cache = self.cache.take().expect("returned after every frame");
        let mut ui: UserInterface<'_, (), iced::Theme, Renderer> =
            UserInterface::build(root, size, cache, &mut self.renderer);
        let (state, _) = ui.update(
            &[Event::Window(window::Event::RedrawRequested(self.now))],
            mouse::Cursor::Unavailable,
            &mut self.renderer,
            &mut clipboard::Null,
            &mut Vec::new(),
        );
        self.asked = matches!(
            state,
            user_interface::State::Updated {
                redraw_request: window::RedrawRequest::NextFrame,
                ..
            }
        );
        self.renderer.reset(Rectangle::with_size(size));
        ui.draw(
            &mut self.renderer,
            &iced::Theme::Light,
            &renderer::Style {
                text_color: Color::BLACK,
            },
            mouse::Cursor::Unavailable,
        );
        self.cache = Some(ui.into_cache());
        self.renderer
            .screenshot_frame(target, Color::WHITE)
            .expect("drawn for its target")
    }
}

/// A picture with the shape it was drawn at.
struct Shot {
    pixels: Vec<u8>,
    shape: Shape,
}

impl Shot {
    fn width(&self) -> u32 {
        (self.shape.window.0 * self.shape.scale).round() as u32
    }

    /// The pixel shown at a logical point.
    fn at_logical(&self, x: f64, y: f64) -> [u8; 3] {
        let s = f64::from(self.shape.scale);
        let (px, py) = ((x * s).floor() as u32, (y * s).floor() as u32);
        let i = ((py * self.width() + px) * 4) as usize;
        [self.pixels[i], self.pixels[i + 1], self.pixels[i + 2]]
    }
}

/// A logical point's distance inside a rectangle (negative outside).
fn inset(r: [f32; 4], x: f64, y: f64) -> f64 {
    let (x0, y0) = (f64::from(r[0]), f64::from(r[1]));
    let (x1, y1) = (x0 + f64::from(r[2]), y0 + f64::from(r[3]));
    (x - x0).min(x1 - x).min(y - y0).min(y1 - y)
}

/// Stored in 8 bits: either value around it.
fn store((lo, hi): (f64, f64)) -> (f64, f64) {
    (
        ((lo * 255.0 + 1e-9).floor() / 255.0).max(0.0),
        ((hi * 255.0 - 1e-9).ceil() / 255.0).min(1.0),
    )
}

/// The one-step reference for one channel: `read` is what the pane read
/// there (the previous frame's pixel), `None` where it read nothing.
///
/// The blends are in the backend's own space (D62, `space`): encoded bytes
/// on tiny-skia, linear light on wgpu, whose stores hold the encoded value
/// of a premultiplied linear one. The filter (`brightness`) runs on stored
/// encoded bytes on both. Every function here is monotonic, so the interval
/// carries through. (Takeover 35: the reference was encoded-space only.)
fn one_step(space: Space, channel: usize, read: Option<u8>) -> (f64, f64) {
    let (to, from) = (|v| space.to_encoded(v), |e| space.of_encoded(e));
    let b = from(f64::from(BLUE[channel]) / 255.0) * f64::from(BLUE_ALPHA);
    let rest = 1.0 - f64::from(BLUE_ALPHA);
    let group = if let Some(p) = read {
        let p = f64::from(p) / 255.0;
        let captured = store((p, p));
        let bright = store((0.5 * captured.0, 0.5 * captured.1));
        // Opaque: the content over it is the group, `S` shows it.
        store((to(b + from(bright.0) * rest), to(b + from(bright.1) * rest)))
    } else {
        let c = from(f64::from(C[channel]) / 255.0);
        let group = store((to(b), to(b)));
        store((to(from(group.0) + c * rest), to(from(group.1) + c * rest)))
    };
    store(store(group))
}

/// Checks a frame against the one-step reference from the frame before
/// (`previous`; `None` for a reader's first frame). `read_before`: the
/// rectangle the pane read a picture over last frame (in `S`), if any.
fn check_step(
    space: Space,
    shot: &Shot,
    previous: Option<&Shot>,
    read_before: Option<[f32; 4]>,
    label: &str,
    failures: &mut Vec<String>,
) -> usize {
    let s = f64::from(shot.shape.scale);
    let mut checked = 0;
    let mut bad = Vec::new();
    let (sw, sh) = shot.shape.source;
    let height = (shot.shape.window.1 * shot.shape.scale).round() as u32;
    for py in 0..height {
        for px in 0..shot.width() {
            let (x, y) = ((f64::from(px) + 0.5) / s, (f64::from(py) + 0.5) / s);
            // In `S`'s space.
            let (sx, sy) = (x - f64::from(AT.0), y - f64::from(AT.1));
            if inset([0.0, 0.0, sw, sh], sx, sy) * s < MARGIN {
                continue;
            }
            let i = ((py * shot.width() + px) * 4) as usize;
            let got = [shot.pixels[i], shot.pixels[i + 1], shot.pixels[i + 2]];
            let want: [(f64, f64); 3] = match shot.shape.pane {
                Some(pane) if inset(pane, sx, sy) * s >= MARGIN => {
                    // `S`'s snapshot (D19): `S` as the frame before completed
                    // it, over all of `S`'s extent then — wherever the pane
                    // lies now, not only where it lay — which inside `S` is
                    // the window's picture then. Nothing past that extent.
                    let then = |p: &Shot| [0.0, 0.0, p.shape.source.0, p.shape.source.1];
                    let read = previous
                        .filter(|p| inset(then(p), sx, sy) * s >= MARGIN)
                        .map(|p| p.at_logical(x, y));
                    // Where the snapshot changes value (the pane's edges
                    // then, `S`'s edges then), resampling blends both sides.
                    if read_before.is_some_and(|r| inset(r, sx, sy).abs() * s < MARGIN)
                        || previous.is_some_and(|p| inset(then(p), sx, sy).abs() * s < MARGIN)
                    {
                        continue;
                    }
                    std::array::from_fn(|c| one_step(space, c, read.map(|r| r[c])))
                }
                Some(pane) if inset(pane, sx, sy).abs() * s < MARGIN => continue,
                _ => std::array::from_fn(|c| {
                    let v = f64::from(C[c]) / 255.0;
                    (v, v)
                }),
            };
            checked += 1;
            for c in 0..3 {
                let v = f64::from(got[c]) / 255.0;
                if v < want[c].0 - 1e-9 || v > want[c].1 + 1e-9 {
                    bad.push(format!(
                        "({px}, {py}) c{c}: {} not in [{:.2}, {:.2}]",
                        got[c],
                        want[c].0 * 255.0,
                        want[c].1 * 255.0
                    ));
                }
            }
        }
    }
    if !bad.is_empty() {
        failures.push(format!(
            "{label}: {} values off the one-step reference, first: {}",
            bad.len(),
            bad[..bad.len().min(4)].join("; ")
        ));
    }
    checked
}

type NativeBoundary = (
    iced_texture_cache::testing::HeldSnapshotVersion,
    (u64, u64, u64, u64),
);

fn same_native_boundary_metadata(
    renderer: &Renderer,
    (before, before_version): &NativeBoundary,
    (now, version): &NativeBoundary,
) -> bool {
    let coherent = if renderer.backend() == iced_texture_cache::Backend::TinySkia {
        before_version == version
    } else {
        let changes = (
            version.1.checked_sub(before_version.1),
            version.2.checked_sub(before_version.2),
            version.3.checked_sub(before_version.3),
        );
        matches!(changes, (Some(content), Some(placement), Some(frame))
            if content == placement && ((content == 0 && frame == 0) || (content > 0 && frame >= content)))
    };
    before_version.0 == version.0
        && coherent
        && iced_texture_cache::testing::held_snapshot_content_version(before) == before_version.1
        && iced_texture_cache::testing::held_snapshot_content_version(now) == version.1
        && iced_texture_cache::testing::held_snapshot_geometry_equal(before, now)
        && iced_texture_cache::testing::held_snapshot_level0_layout(before)
            == iced_texture_cache::testing::held_snapshot_level0_layout(now)
}

fn same_native_boundary(
    renderer: &mut Renderer,
    previous: Option<&NativeBoundary>,
    current: Option<&NativeBoundary>,
) -> bool {
    let (Some(previous), Some(current)) = (previous, current) else {
        return false;
    };
    same_native_boundary_metadata(renderer, previous, current)
        && iced_texture_cache::testing::held_snapshot_level_bytes(renderer, &previous.0, 0)
            .expect("previous completed native source")
            == iced_texture_cache::testing::held_snapshot_level_bytes(renderer, &current.0, 0)
                .expect("current completed native source")
}

/// Draws every authored frame against the one-step reference and then checks
/// the settled picture against the never-stopping reference.
fn run_shapes(
    renderer: fn() -> Renderer,
    name: &str,
    shapes: &[Shape],
    failures: &mut Vec<String>,
) {
    let src = TextureCache::new();
    let mut window = Window::new(renderer());
    let mut previous: Option<Shot> = None;
    let mut previous_boundary = None;
    let mut read_before: Option<[f32; 4]> = None;
    let mut checked = 0;
    for (frame, shape) in shapes.iter().enumerate() {
        let mut boundary = None;
        let pixels = window.frame_with_hook(
            source_at(&src, &src, shape),
            shape.window,
            shape.scale,
            |renderer| {
                boundary = iced_texture_cache::testing::hold_snapshot_version(renderer, &src).zip(
                    iced_texture_cache::testing::snapshot_version(renderer, &src),
                );
            },
        );
        let shot = Shot {
            pixels,
            shape: *shape,
        };
        if let Ok(dir) = std::env::var("FEEDBACK_DUMP") {
            let height = (shape.window.1 * shape.scale).round() as u32;
            let mut file = format!("P6 {} {height} 255\n", shot.width()).into_bytes();
            file.extend(shot.pixels.chunks(4).flat_map(|p| [p[0], p[1], p[2]]));
            std::fs::write(format!("{dir}/{}-{frame}.ppm", &name[..1]), file).expect("dump");
        }
        let label = format!("{name}, frame {frame} ({shape:?})");
        let space = Space::of(&window.renderer);
        checked += check_step(
            space,
            &shot,
            previous.as_ref(),
            read_before,
            &label,
            failures,
        );
        if shape.pane.is_some() && !window.asked {
            // A completed fixed point need not ask again. Changed authored
            // inputs still require a wake, even when the previous source was
            // fixed. Read native bytes only after update has decided its wake.
            let fixed = previous
                .as_ref()
                .is_some_and(|before| before.shape == shot.shape && before.pixels == shot.pixels)
                && same_native_boundary(
                    &mut window.renderer,
                    previous_boundary.as_ref(),
                    boundary.as_ref(),
                );
            if !fixed {
                failures.push(format!(
                    "{label}: the feedback did not ask for the next frame"
                ));
            }
        }
        previous_boundary = boundary;
        read_before = shape.pane;
        previous = Some(shot);
    }
    let last = *shapes.last().expect("a frame");
    let (settled, run) = settle(&mut window, &src, &last);
    // The reference: the same frames, every capture published, 60 frames.
    feedback_never_same(true);
    let reference = TextureCache::new();
    let mut always = Window::new(renderer());
    let mut want = Vec::new();
    for frame in 0..60 {
        let shape = shapes.get(frame).unwrap_or(&last);
        want = always.frame(
            source_at(&reference, &reference, shape),
            shape.window,
            shape.scale,
        );
    }
    feedback_never_same(false);
    let differ = settled
        .chunks(4)
        .zip(want.chunks(4))
        .filter(|(a, b)| a != b)
        .count();
    println!(
        "{name}: {checked} px checked over {} frames; settled after {run} more frames, \
         {differ} px from the never-stopping reference",
        shapes.len()
    );
    if differ != 0 || run >= 60 {
        failures.push(format!(
            "{name}: settled after {run} frames, {differ} px from the never-stopping reference"
        ));
    }
}

/// `S` placed in the window.
fn source_at(cache: &TextureCache, reads: &TextureCache, shape: &Shape) -> El<'static> {
    at(AT.0, AT.1, source(cache, reads, shape))
}

/// Draws `shape` until the window stops asking (at most 60 frames), then
/// four more, drawn though nobody asked: each the same picture. A frame the
/// feedback did not ask for may have changed the source, so it asks for one
/// more (D12's wake), which then finds the fixed point and stops: never two
/// asks running. Returns the settled picture and how many frames it took.
fn settle(window: &mut Window, src: &TextureCache, shape: &Shape) -> (Vec<u8>, usize) {
    let mut run = 0;
    let mut last = Vec::new();
    while run < 60 {
        last = window.frame(source_at(src, src, shape), shape.window, shape.scale);
        run += 1;
        if !window.asked {
            break;
        }
    }
    let mut asked = vec![window.asked];
    let filters_before = (
        iced_texture_cache::testing::filter_runs(),
        iced_texture_cache::testing::backdrop_filter_runs(),
        iced_texture_cache::testing::canonical_software_backdrop_filter_runs(),
    );
    for extra in 0..4 {
        let again = window.frame(source_at(src, src, shape), shape.window, shape.scale);
        asked.push(window.asked);
        assert_eq!(again, last, "settled, frame {extra} after: changed");
    }
    eprintln!(
        "feedback stable extra frames: filter_runs={} backdrop_filter_runs={} canonical_software_F={} asked={asked:?}",
        iced_texture_cache::testing::filter_runs() - filters_before.0,
        iced_texture_cache::testing::backdrop_filter_runs() - filters_before.1,
        iced_texture_cache::testing::canonical_software_backdrop_filter_runs() - filters_before.2,
    );
    assert_eq!(
        iced_texture_cache::testing::canonical_software_backdrop_filter_runs(),
        filters_before.2,
        "unchanged settled feedback must retain its canonical software F across unrelated redraws"
    );
    assert!(
        !asked.windows(2).any(|pair| pair[0] && pair[1]),
        "settled: asks run on {asked:?}"
    );
    (last, run)
}

const PANE: [f32; 4] = [20.0, 15.0, 30.0, 20.0];

fn base() -> Shape {
    Shape {
        window: (120.0, 80.0),
        scale: 1.0,
        source: (100.0, 60.0),
        pane: Some(PANE),
    }
}

/// The source past one texture (tiles forced: past 1 024 texels), the pane
/// across a tile seam; then the pane resized, the window resized, the scale
/// changed (1 → 2 → 1.5).
fn assert_feedback_through_changes(renderer: fn() -> Renderer) {
    let mut failures = Vec::new();
    // Tiles.
    force_tiles(true);
    let wide = Shape {
        window: (1112.0, 72.0),
        source: (1100.0, 60.0),
        pane: Some([1004.0, 20.0, 40.0, 24.0]),
        ..base()
    };
    run_shapes(renderer, "source in tiles", &[wide; 8], &mut failures);
    force_tiles(false);
    // Resize and scale.
    let grown = Shape {
        pane: Some([20.0, 15.0, 44.0, 28.0]),
        ..base()
    };
    let wider = Shape {
        window: (140.0, 90.0),
        ..grown
    };
    let shapes = [base(), base(), base(), grown, grown, wider, wider, wider];
    run_shapes(renderer, "resized", &shapes, &mut failures);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn feedback_through_tiles_and_resizes() {
    assert_feedback_through_changes(headless_tiny_skia);
}

struct RestoreOversizedFeedback {
    composition_runs: bool,
    surface_tiles: Option<u32>,
    max_texture_size: Option<u32>,
    snapshot_tiling: SnapshotTiling,
}

impl RestoreOversizedFeedback {
    fn new() -> Self {
        Self {
            composition_runs: iced_texture_cache::testing::composition_runs_enabled(),
            surface_tiles: iced_texture_cache::testing::force_surface_tiles_setting(),
            max_texture_size: iced_texture_cache::testing::simulated_max_texture_size(),
            snapshot_tiling: iced_texture_cache::testing::snapshot_tiling_setting(),
        }
    }
}

impl Drop for RestoreOversizedFeedback {
    fn drop(&mut self) {
        iced_texture_cache::testing::composition_runs(self.composition_runs);
        iced_texture_cache::testing::force_surface_tiles(self.surface_tiles);
        iced_texture_cache::testing::simulate_max_texture_size(self.max_texture_size);
        iced_texture_cache::testing::snapshot_tiling(self.snapshot_tiling);
    }
}

#[derive(Clone, Copy, Debug)]
struct FeedbackStorage {
    name: &'static str,
    snapshot: SnapshotTiling,
    surface_tiles: Option<u32>,
    max_texture_size: Option<u32>,
}

impl FeedbackStorage {
    fn configure(self) {
        iced_texture_cache::testing::snapshot_tiling(self.snapshot);
        iced_texture_cache::testing::force_surface_tiles(self.surface_tiles);
        iced_texture_cache::testing::simulate_max_texture_size(self.max_texture_size);
    }
}

fn trace_initial_feedback(window: &Window, pixels: &[u8], shape: &Shape, name: &str) {
    let width = (shape.window.0 * shape.scale).round() as usize;
    let offset = (5 * width + 100) * 4;
    eprintln!(
        "feedback display {} frame0 screen=(100,5) rgba={:?}",
        name,
        &pixels[offset..offset + 4]
    );
    let composites = iced_texture_cache::testing::take_composites();
    iced_texture_cache::testing::log_composites(false);
    for composite in composites {
        let m = composite.to_device;
        if m[6..] != [0.0, 0.0, 1.0] {
            continue;
        }
        let det = m[0] * m[4] - m[1] * m[3];
        if det == 0.0 {
            continue;
        }
        // Source native(96,2) subtracts2px bleed and adds AT.
        let (dx, dy) = (100.5 - m[2], 5.5 - m[5]);
        let local = [
            (m[4] * dx - m[1] * dy) / det,
            (-m[3] * dx + m[0] * dy) / det,
        ];
        let bounds = composite.bounds;
        if local[0] < f64::from(bounds.x)
            || local[1] < f64::from(bounds.y)
            || local[0] >= f64::from(bounds.x + bounds.width)
            || local[1] >= f64::from(bounds.y + bounds.height)
        {
            continue;
        }
        if let Some((size, bytes)) =
            iced_texture_cache::testing::texture_bytes(&window.renderer, composite.texture)
        {
            let x = ((local[0] - f64::from(bounds.x)) / f64::from(bounds.width)
                * f64::from(size.width))
            .floor() as usize;
            let y = ((local[1] - f64::from(bounds.y)) / f64::from(bounds.height)
                * f64::from(size.height))
            .floor() as usize;
            let offset = (y * size.width as usize + x) * 4;
            eprintln!(
                "feedback producer {} frame0 composite={composite:?} size={size:?} texel=({x},{y}) rgba={:?}",
                name,
                &bytes[offset..offset + 4]
            );
        }
    }
}

fn trace_initial_native_feedback(
    renderer: &Renderer,
    held: &iced_texture_cache::testing::HeldSnapshotVersion,
    name: &str,
) {
    let layout = iced_texture_cache::testing::held_snapshot_level0_layout(held);
    let parts = iced_texture_cache::testing::held_snapshot_level0_parts(held);
    for (part, (grid, size, owned)) in parts.iter().zip(layout) {
        let (x, y) = (96_i64 - i64::from(grid.0), 2_i64 - i64::from(grid.1));
        if x >= 0 && y >= 0 && x < i64::from(size.width) && y < i64::from(size.height) {
            let (actual_size, bytes) =
                iced_texture_cache::testing::texture_bytes(renderer, part.id())
                    .expect("raw old native snapshot part");
            assert_eq!(actual_size, size);
            let offset = (y as usize * size.width as usize + x as usize) * 4;
            eprintln!(
                "feedback rawpart {} before_frame1 logical=(96,2) grid={grid:?} owned={owned:?} rgba={:?}",
                name,
                &bytes[offset..offset + 4]
            );
        }
    }
}

type FeedbackSequence = (
    Vec<(Vec<u8>, bool)>,
    Vec<Size<u32>>,
    Vec<u8>,
    Vec<Option<(Size<u32>, Vec<u8>)>>,
);

/// Draws exactly the authored sequence, without the settling/reference tail
/// `run_shapes` adds. Changing only physical partitions may not change one
/// rendered byte. Comparison completion is asynchronous, so its redraw can
/// arrive on a different authored frame without changing the recurrence.
fn feedback_sequence(
    renderer: fn() -> Renderer,
    storage: FeedbackStorage,
    shapes: &[Shape],
) -> FeedbackSequence {
    storage.configure();
    let source = TextureCache::new();
    let mut window = Window::new(renderer());
    let mut native_boundaries = Vec::new();
    let frames = shapes
        .iter()
        .enumerate()
        .map(|(frame, shape)| {
            eprintln!("oversized feedback {} frame {frame}", storage.name);
            if frame == 0 { iced_texture_cache::testing::log_composites(true); }
            let mut held_boundary = None;
            let pixels = if frame > 0 {
                window.frame_with_hook(
                    source_at(&source, &source, shape),
                    shape.window,
                    shape.scale,
                    |renderer| {
                        let held = iced_texture_cache::testing::hold_snapshot_version(renderer, &source);
                        if frame == 1 {
                            assert!(held.is_some(), "frame 0 feedback snapshot is published at frame 1 begin");
                        }
                        let native = held.map(|held| {
                            eprintln!("feedback boundary {} before_frame={frame} content_version={} layout={:?}",
                                storage.name,
                                iced_texture_cache::testing::held_snapshot_content_version(&held),
                                iced_texture_cache::testing::held_snapshot_level0_layout(&held));
                            if frame == 1 {
                                trace_initial_native_feedback(renderer, &held, storage.name);
                            }
                            let native = iced_texture_cache::testing::held_snapshot_level_bytes(renderer, &held, 0)
                                .expect("published feedback has native level-zero bytes");
                            held_boundary = Some(held);
                            native
                        });
                        if native.is_none() {
                            eprintln!("feedback boundary {} before_frame={frame} unpublished", storage.name);
                        }
                        native_boundaries.push(native);
                    },
                )
            } else {
                window.frame(source_at(&source, &source, shape), shape.window, shape.scale)
            };
            if frame == 0 {
                trace_initial_feedback(&window, &pixels, shape, storage.name);
            }
            if let Some(held) = held_boundary {
                let (size, bytes) = iced_texture_cache::testing::held_snapshot_level_bytes(
                    &mut window.renderer, &held, 0).expect("held old version survives this frame's draw");
                let (old_size, old_bytes) = native_boundaries.last().and_then(Option::as_ref)
                    .expect("retained version had a pre-draw capture");
                assert_eq!(&size, old_size, "held old native logical extent changed during draw");
                assert_native_bytes_equal(&format!("{} held-through-frame-{frame}", storage.name),
                    &bytes, old_bytes);
            }
            (pixels, window.asked)
        })
        .collect();
    let held = iced_texture_cache::testing::hold_snapshot_version(&window.renderer, &source)
        .expect("the feedback source has a published native snapshot version");
    if storage.name == "cap-only" {
        eprintln!(
            "cap-only publication content_version={} layout={:?}",
            iced_texture_cache::testing::held_snapshot_content_version(&held),
            iced_texture_cache::testing::held_snapshot_level0_layout(&held)
        );
    }
    let parts = iced_texture_cache::testing::held_snapshot_level0_parts(&held)
        .iter()
        .map(|part| {
            iced_texture_cache::testing::texture_bytes(&window.renderer, part.id())
                .expect("a published feedback snapshot part has native bytes")
                .0
        })
        .collect();
    let native =
        iced_texture_cache::testing::held_snapshot_level_bytes(&mut window.renderer, &held, 0)
            .expect("a published feedback snapshot has native level-zero bytes")
            .1;
    (frames, parts, native, native_boundaries)
}

fn assert_feedback_frames_equal(
    label: &str,
    got: &[(Vec<u8>, bool)],
    want: &[(Vec<u8>, bool)],
    shapes: &[Shape],
) {
    assert_eq!(got.len(), want.len(), "{label}: authored feedback frames");
    for (frame, ((got, _), (want, _))) in got.iter().zip(want).enumerate() {
        assert_eq!(
            got.len(),
            want.len(),
            "{label}: feedback frame {frame} byte lengths"
        );
        let mut count = 0;
        let mut worst = 0;
        let mut first = None;
        for (byte, (a, b)) in got.iter().zip(want).enumerate() {
            let difference = a.abs_diff(*b);
            if difference != 0 {
                count += 1;
                worst = worst.max(difference);
                if first.is_none() {
                    first = Some((byte / 4, *a, *b));
                }
            }
        }
        let first = first.map(|(pixel, got, want)| {
            (
                pixel % (shapes[frame].window.0 as usize),
                pixel / (shapes[frame].window.0 as usize),
                got,
                want,
            )
        });
        assert_eq!(
            count, 0,
            "{label}: physical snapshot/P/filter partitioning changes feedback frame {frame} in {count} values, by up to {worst}; first (x, y, got, want) = {first:?}"
        );
    }
}

fn assert_native_bytes_equal(label: &str, got: &[u8], want: &[u8]) {
    assert_eq!(
        got.len(),
        want.len(),
        "{label} native level-zero byte lengths"
    );
    let mut differences = 0;
    let mut first = None;
    for (index, (a, b)) in got.iter().zip(want).enumerate() {
        if a != b {
            differences += 1;
            if first.is_none() {
                first = Some((index, *a, *b));
            }
        }
    }
    assert_eq!(
        differences, 0,
        "{label} native level zero changed in {differences} bytes; first={first:?}"
    );
}

fn oversized_feedback_variants() -> [FeedbackStorage; 4] {
    [
        FeedbackStorage {
            name: "snapshot-only",
            snapshot: SnapshotTiling::Tiles {
                side: 32,
                reuse: true,
            },
            surface_tiles: None,
            max_texture_size: None,
        },
        FeedbackStorage {
            name: "surface-only",
            snapshot: SnapshotTiling::Whole,
            surface_tiles: Some(32),
            max_texture_size: None,
        },
        FeedbackStorage {
            name: "cap-only",
            snapshot: SnapshotTiling::Whole,
            surface_tiles: None,
            max_texture_size: Some(64),
        },
        FeedbackStorage {
            name: "combined",
            snapshot: SnapshotTiling::Tiles {
                side: 32,
                reuse: true,
            },
            surface_tiles: Some(32),
            max_texture_size: Some(64),
        },
    ]
}

/// D8 + D4: feedback's state is the source-owned snapshot, not a pane-sized
/// capture. Both source and pane are wider than the simulated backend limit;
/// snapshot tiles, the pane P surface and filtered B are physically multipart
/// but remain one logical previous-frame recurrence.
fn assert_oversized_feedback_source_and_pane(renderer: fn() -> Renderer) {
    let _restore = RestoreOversizedFeedback::new();
    iced_texture_cache::testing::composition_runs(true);

    let first = Shape {
        window: (184.0, 58.0),
        scale: 1.0,
        source: (172.0, 44.0),
        pane: Some([8.0, 8.0, 152.0, 24.0]),
    };
    let resized = Shape {
        window: (188.0, 62.0),
        source: (176.0, 48.0),
        pane: Some([5.0, 7.0, 164.0, 28.0]),
        ..first
    };
    // Repetition crosses several immutable boundaries (and lets GPU feedback
    // comparisons complete); resizing changes membership and every relevant
    // logical extent while both panes remain larger than the 64-texel cap.
    let shapes = [
        first, first, first, first, resized, resized, resized, resized, first, first,
    ];

    let whole_storage = FeedbackStorage {
        name: "whole",
        snapshot: SnapshotTiling::Whole,
        surface_tiles: None,
        max_texture_size: None,
    };
    let (whole, whole_parts, whole_native, whole_native_boundaries) =
        feedback_sequence(renderer, whole_storage, &shapes);
    assert_eq!(
        whole_parts.len(),
        1,
        "the fitting reference is one snapshot"
    );

    // Keep the whole reference fixed while changing one storage mechanism at
    // a time. This localizes a recurrence mismatch without weakening the
    // byte-for-byte assertion or changing the authored sequence.
    for storage in oversized_feedback_variants() {
        let before_surfaces = iced_texture_cache::testing::surface_tile_records();
        let (frames, parts, native, native_boundaries) =
            feedback_sequence(renderer, storage, &shapes);
        // A forced surface layout partitions the authored P surface only;
        // with Whole snapshots and no simulated device cap, its native F
        // snapshot is intentionally still one allocation. Native multipart
        // proof belongs to snapshot tiling and/or the cap variants below.
        let native_partitioned = !matches!(storage.snapshot, SnapshotTiling::Whole)
            || storage.max_texture_size.is_some();
        if native_partitioned {
            assert!(
                parts.len() > 1,
                "{} must publish more than one physical snapshot part: {parts:?}",
                storage.name
            );
            assert!(
                parts
                    .iter()
                    .all(|size| size.width <= 64 && size.height <= 64),
                "{} allocations must fit the simulated device cap: {parts:?}",
                storage.name
            );
        }
        if storage.surface_tiles.is_some() {
            assert!(
                iced_texture_cache::testing::surface_tile_records() > before_surfaces,
                "{} must record a multipart P surface",
                storage.name
            );
        }
        assert_eq!(native_boundaries.len(), shapes.len() - 1);
        assert_eq!(native_boundaries.len(), whole_native_boundaries.len());
        for (boundary, (got, want)) in native_boundaries
            .iter()
            .zip(&whole_native_boundaries)
            .enumerate()
        {
            let label = format!("{} before-frame-{}", storage.name, boundary + 1);
            assert_eq!(
                got.is_some(),
                want.is_some(),
                "{label} native publication presence"
            );
            if let (Some((size, bytes)), Some((whole_size, whole_bytes))) = (got, want) {
                assert_eq!(size, whole_size, "{label} native logical dimensions");
                assert_native_bytes_equal(&label, bytes, whole_bytes);
            }
        }
        assert_native_bytes_equal(&format!("{} final", storage.name), &native, &whole_native);
        assert_feedback_frames_equal(storage.name, &frames, &whole, &shapes);
    }

    // Independently retain D8's approved previous-frame arithmetic and fixed
    // point proof; exact equality above does not define the recurrence.
    let mut failures = Vec::new();
    run_shapes(
        renderer,
        "oversized source and pane",
        &shapes,
        &mut failures,
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn oversized_feedback_source_and_pane_are_partition_invariant() {
    assert_oversized_feedback_source_and_pane(headless_tiny_skia);
}

/// The scale changed while feedback runs (1 → 2 → 1.5): the frame after a
/// change reads the previous frame's picture carried to the new scale.
/// Red before takeover 12's fix: the boundary's capture drew the frame's
/// new pictures (written by `update`) over the frame before's textures, so
/// at 1 → 2 the source's scale-1 texture was read as a scale-2 one and the
/// carried picture covered a quarter of the pane (4 423 channel values off
/// on the CPU).
fn assert_feedback_through_scale_changes(renderer: fn() -> Renderer) {
    let mut failures = Vec::new();
    let doubled = Shape {
        scale: 2.0,
        ..base()
    };
    let fractional = Shape {
        scale: 1.5,
        ..base()
    };
    let shapes = [
        base(),
        base(),
        doubled,
        doubled,
        doubled,
        fractional,
        fractional,
    ];
    run_shapes(renderer, "rescaled", &shapes, &mut failures);
    // The same class (the boundary drawing the frame's new geometry over
    // the textures of the frame before): the source itself resized, and a
    // source in tiles rescaled. (The resized source cannot tell the two
    // apart: it is one colour, stretched or not; it stays green with the
    // fix off. The tiled one is red then.)
    let grown = Shape {
        source: (110.0, 66.0),
        ..base()
    };
    let shapes = [base(), base(), grown, grown, grown];
    run_shapes(renderer, "source resized", &shapes, &mut failures);
    force_tiles(true);
    let wide = Shape {
        window: (1112.0, 72.0),
        source: (1100.0, 60.0),
        pane: Some([1004.0, 20.0, 40.0, 24.0]),
        ..base()
    };
    let wide_doubled = Shape { scale: 2.0, ..wide };
    let shapes = [wide, wide, wide_doubled, wide_doubled, wide_doubled];
    run_shapes(renderer, "tiles rescaled", &shapes, &mut failures);
    force_tiles(false);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn feedback_through_scale_changes() {
    assert_feedback_through_scale_changes(headless_tiny_skia);
}

/// The reader removed mid-feedback: `S` draws as a fresh window draws it
/// without the pane, and the window stops asking. Added again: it keeps
/// nothing of before; its first frame reads `S`'s snapshot (`S` was drawn
/// the frame before, D19's first read), and it draws frame for frame as a
/// fresh window that drew `S` without the pane first.
fn assert_reader_lifetime(renderer: fn() -> Renderer) {
    let src = TextureCache::new();
    let mut window = Window::new(renderer());
    let with = base();
    let without = Shape {
        pane: None,
        ..base()
    };
    for _ in 0..4 {
        let _ = window.frame(source_at(&src, &src, &with), with.window, 1.0);
    }
    let fresh_without = Window::new(renderer()).frame(
        source_at(&TextureCache::new(), &TextureCache::new(), &without),
        without.window,
        1.0,
    );
    let mut asked = Vec::new();
    let mut removed = Vec::new();
    for frame in 0..4 {
        let got = window.frame(source_at(&src, &src, &without), without.window, 1.0);
        assert_eq!(
            got, fresh_without,
            "removed, frame {frame}: as a fresh window"
        );
        asked.push(window.asked);
        removed = got;
    }
    println!("reader removed: asked {asked:?}");
    assert!(
        !asked[1..].iter().any(|a| *a),
        "the window stops asking once the reader is gone: {asked:?}"
    );
    // Added again: `S` was drawn before, so the pane reads `S`'s snapshot
    // from its first frame (D19's first read) — the one-step reference from
    // the last frame without it — and from then on draws as a fresh window
    // that drew `S` without the pane first, frame for frame, asking alike.
    let other = TextureCache::new();
    let mut fresh = Window::new(renderer());
    let _ = fresh.frame(source_at(&other, &other, &without), without.window, 1.0);
    for frame in 0..6 {
        let got = window.frame(source_at(&src, &src, &with), with.window, 1.0);
        if frame == 0 {
            let mut failures = Vec::new();
            let before = Shot {
                pixels: removed.clone(),
                shape: without,
            };
            let shot = Shot {
                pixels: got.clone(),
                shape: with,
            };
            let space = Space::of(&window.renderer);
            let _ = check_step(
                space,
                &shot,
                Some(&before),
                None,
                "added again",
                &mut failures,
            );
            assert!(failures.is_empty(), "{}", failures.join("\n"));
        }
        let want = fresh.frame(source_at(&other, &other, &with), with.window, 1.0);
        assert_eq!(got, want, "added again, frame {frame}: as a fresh window's");
        assert_eq!(
            window.asked, fresh.asked,
            "added again, frame {frame}: asks alike"
        );
    }
}

#[test]
fn a_reader_removed_and_added_again() {
    assert_reader_lifetime(headless_tiny_skia);
}

/// A cycle (`A`'s pane reads `B`, `B`'s reads `A`) whose `B` is removed
/// mid-feedback: `A`'s pane no longer reads feedback, and the window
/// settles; every frame after is the same.
fn assert_cycle_source_removed(renderer: fn() -> Renderer) {
    let (a, b) = (TextureCache::new(), TextureCache::new());
    let shape = base();
    let both = |a: &TextureCache, b: &TextureCache| -> El<'static> {
        iced::widget::stack![
            at(AT.0, AT.1, source(a, b, &shape)),
            at(AT.0 + 110.0, AT.1, source(b, a, &shape)),
        ]
        .into()
    };
    let size = (230.0, 80.0);
    let mut window = Window::new(renderer());
    for _ in 0..5 {
        let _ = window.frame(both(&a, &b), size, 1.0);
    }
    let alone = || at(AT.0, AT.1, source(&a, &b, &shape));
    let mut shots = Vec::new();
    let mut asked = Vec::new();
    for _ in 0..6 {
        shots.push(window.frame(alone(), size, 1.0));
        asked.push(window.asked);
    }
    println!("cycle source removed: asked {asked:?}");
    for (frame, shot) in shots.iter().enumerate().skip(2) {
        assert_eq!(shot, &shots[1], "frame {frame} after the removal: settled");
    }
    assert!(!asked[2..].iter().any(|a| *a), "stops asking: {asked:?}");
}

#[test]
fn a_cycle_source_removed() {
    assert_cycle_source_removed(headless_tiny_skia);
}

#[cfg(feature = "wgpu")]
mod gpu {
    use super::*;

    /// Tests here whose GPU renderer uses more than the default video memory.
    const GPU_MIB: &[(&str, u64)] = &[];

    fn headless_wgpu() -> Renderer {
        iced_texture_cache::testing::gpu_permit::weighted(GPU_MIB, 160, || {
            iced_test::futures::futures::executor::block_on(
                <Renderer as iced::advanced::renderer::Headless>::new(
                    iced::Font::DEFAULT,
                    iced::Pixels(16.0),
                    Some("wgpu"),
                ),
            )
        })
        .expect("a GPU adapter is available")
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn feedback_through_tiles_and_resizes() {
        assert_feedback_through_changes(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn oversized_feedback_source_and_pane_are_partition_invariant() {
        assert_oversized_feedback_source_and_pane(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn feedback_through_scale_changes() {
        assert_feedback_through_scale_changes(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_reader_removed_and_added_again() {
        assert_reader_lifetime(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn completed_native_feedback_fixed_point_keeps_changed_input_wakes() {
        assert_completed_native_feedback_fixed_point_keeps_changed_input_wakes(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_cycle_source_removed() {
        assert_cycle_source_removed(headless_wgpu);
    }
}

struct NativeWakeSample {
    shot: Shot,
    asked: bool,
    boundary: Option<NativeBoundary>,
}

fn native_wake_samples(
    window: &mut Window,
    source: &TextureCache,
    shape: Shape,
) -> Vec<NativeWakeSample> {
    let mut samples: Vec<NativeWakeSample> = Vec::new();
    let mut failures = Vec::new();
    for frame in 0..9 {
        let mut boundary = None;
        let pixels = window.frame_with_hook(
            source_at(source, source, &shape),
            shape.window,
            shape.scale,
            |renderer| {
                boundary = iced_texture_cache::testing::hold_snapshot_version(renderer, source)
                    .zip(iced_texture_cache::testing::snapshot_version(
                        renderer, source,
                    ));
            },
        );
        let shot = Shot { pixels, shape };
        let previous = samples.last().map(|sample| &sample.shot);
        let _ = check_step(
            Space::of(&window.renderer),
            &shot,
            previous,
            previous.and_then(|shot| shot.shape.pane),
            &format!("native fixed point frame {frame}"),
            &mut failures,
        );
        samples.push(NativeWakeSample {
            shot,
            asked: window.asked,
            boundary,
        });
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    samples
}

fn assert_completed_native_feedback_fixed_point_keeps_changed_input_wakes(make: fn() -> Renderer) {
    struct RestoreTiles(bool);
    impl Drop for RestoreTiles {
        fn drop(&mut self) {
            force_tiles(self.0);
        }
    }
    let _restore = RestoreOversizedFeedback::new();
    let _tiles = RestoreTiles(iced_texture_cache::testing::force_tiles_setting());
    force_tiles(true);
    let source = TextureCache::new();
    let mut window = Window::new(make());
    let wide = Shape {
        window: (1112.0, 72.0),
        source: (1100.0, 60.0),
        pane: Some([1004.0, 20.0, 40.0, 24.0]),
        ..base()
    };
    let samples = native_wake_samples(&mut window, &source, wide);
    let changed = Shape {
        pane: Some([1004.0, 20.0, 48.0, 24.0]),
        ..wide
    };
    let pixels = window.frame(
        source_at(&source, &source, &changed),
        changed.window,
        changed.scale,
    );
    let changed_asked = window.asked;
    let shot = Shot {
        pixels,
        shape: changed,
    };
    // Retain immutable native owners at begin, but postpone all byte readback
    // until the original update/wake decisions have finished. In particular,
    // an extra GPU mapping must not make a comparison ready before update.
    let native: Vec<_> = samples
        .iter()
        .map(|sample| {
            sample.boundary.as_ref().map(|(held, _)| {
                iced_texture_cache::testing::held_snapshot_level_bytes(
                    &mut window.renderer,
                    held,
                    0,
                )
                .expect("completed native source bytes")
            })
        })
        .collect();
    for (frame, sample) in samples.iter().enumerate() {
        let equal_native =
            frame > 0 && native[frame].is_some() && native[frame] == native[frame - 1];
        let equal_screen = frame > 0 && sample.shot.pixels == samples[frame - 1].shot.pixels;
        eprintln!(
            "native fixed point before_frame={frame} version={:?} asked={} native_equal_previous={equal_native} screen_equal_previous={equal_screen}",
            sample.boundary.as_ref().map(|(_, version)| version),
            sample.asked
        );
    }
    for frame in [6, 7, 8] {
        assert!(
            native[frame].is_some(),
            "completed native source at boundary {frame}"
        );
        assert_eq!(
            native[frame], native[6],
            "every native source texel is unchanged at boundary {frame}"
        );
        assert_eq!(
            samples[frame].shot.pixels, samples[5].shot.pixels,
            "complete displayed fixed point at frame {frame}"
        );
        assert!(
            same_native_boundary_metadata(
                &window.renderer,
                samples[6]
                    .boundary
                    .as_ref()
                    .expect("boundary 6 publication"),
                samples[frame]
                    .boundary
                    .as_ref()
                    .expect("completed publication"),
            ),
            "boundary {frame} keeps exact geometry/layout and coherent versions"
        );
    }
    assert!(
        !samples[7].asked,
        "the observed wake red is the byte-exact native fixed point"
    );
    assert!(changed_asked, "a changed pane input must wake feedback");
    let mut failures = Vec::new();
    let _ = check_step(
        Space::of(&window.renderer),
        &shot,
        samples.last().map(|sample| &sample.shot),
        wide.pane,
        "changed input after native fixed point",
        &mut failures,
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Inspect the completed native source, independently of its opaque screen
/// composite, at the precise boundary where the eight-frame wake check fails.
#[test]
fn completed_native_feedback_fixed_point_keeps_changed_input_wakes() {
    assert_completed_native_feedback_fixed_point_keeps_changed_input_wakes(headless_tiny_skia);
}
