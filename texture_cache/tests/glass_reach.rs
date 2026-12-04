//! D13: a pane of glass's derivative covers its source grown by the whole
//! chain's reach, so which path draws a named read — glass (shared and
//! cached) or the pane's grid (the reference: a group, a filter, a polygon
//! clip, Mirror, feedback) — never changes where the filter draws.
//!
//! - glass against the grid path, across the source's edges, for a blur, a
//!   chain with a drop shadow (an offset reach) and colour functions, with
//!   the source at whole and at fractional positions, and for each feature
//!   that switches paths and can be compared (corners, opacity, a member):
//!   equal outside what the feature itself changes;
//! - glass over a layer in tiles (cells) and over the same layer in one
//!   texture: the same picture, spill included;
//! - a derivative too large for one texture where its source fits: read in
//!   cells, the same picture as when it fits.
//!
//! Each comparison names what is excluded and why; nothing is tolerated
//! that is not explained.
#![cfg(feature = "tiny-skia")]

#[path = "support/direct_glass.rs"]
mod direct_glass;

use std::time::Duration;

use direct_glass::CompositionRuns;

use iced::advanced::Renderer as _;
use iced::advanced::renderer::Headless as _;
use iced::advanced::{clipboard, renderer};
use iced::time::Instant;
use iced::{Color, Event, Padding, Rectangle, Size, Vector, mouse, window};
use iced_animate::filter::{DropShadow, Filter, FilterList};
use iced_animate::values::Length;
use iced_animate::widget::shape;
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::effect::Backdrop;
use iced_texture_cache::testing::{
    canonical_glass_builds, discovery_counts, force_tiles, glass_records, group_surface_records,
    headless_tiny_skia, simulate_max_texture_size,
};
use iced_texture_cache::transform::{TransformList, TransformOrigin};
use iced_texture_cache::{
    FilterQuality, PixelSnap, Renderer, TextureCache, cached, column, container, frosted, layer,
    row, scrollable, stack,
};

type El<'a> = iced_texture_cache::Element<'a, ()>;

const RED: Color = Color::from_rgb(1.0, 0.0, 0.0);
const BLUE: Color = Color::from_rgb(0.0, 0.0, 1.0);

fn fixture_glass(
    source: &TextureCache,
    frost: iced_texture_cache::Frost,
    opacity: f32,
    size: Size,
) -> El<'static> {
    if iced_texture_cache::testing::composition_runs_enabled() {
        frosted(source.clone())
            .radius(frost.radius)
            .filter(frost.filter)
            .border_radius(frost.corners)
            .opacity(opacity)
            .width(size.width)
            .height(size.height)
            .into()
    } else {
        direct_glass::pane(source, frost, opacity, size)
    }
}

/// Three frames of `root` (glass reads its source as of the frame before at
/// worst), the last read back.
fn shot(renderer: &mut Renderer, root: impl Fn() -> El<'static>, size: Size) -> Vec<u8> {
    let mut cache = user_interface::Cache::default();
    let mut out = Vec::new();
    for frame in 0..3_u64 {
        let mut ui: UserInterface<'_, (), iced::Theme, Renderer> =
            UserInterface::build(root(), size, cache, renderer);
        let now = Instant::now() + Duration::from_millis(16 * (frame + 1));
        let _ = ui.update(
            &[Event::Window(window::Event::RedrawRequested(now))],
            mouse::Cursor::Unavailable,
            renderer,
            &mut clipboard::Null,
            &mut Vec::new(),
        );
        renderer.reset(Rectangle::with_size(size));
        ui.draw(
            renderer,
            &iced::Theme::Light,
            &renderer::Style {
                text_color: Color::BLACK,
            },
            mouse::Cursor::Unavailable,
        );
        cache = ui.into_cache();
        out = renderer.screenshot(
            Size::new(size.width as u32, size.height as u32),
            1.0,
            Color::WHITE,
        );
    }
    out
}

/// The chains compared: a blur; a blur, a drop shadow (an offset reach
/// past the source on two sides only) and colour functions.
fn chains() -> Vec<(&'static str, f32, FilterList)> {
    vec![
        ("blur", 6.0, FilterList::none()),
        (
            "shadow",
            3.0,
            FilterList::new([
                Filter::DropShadow(
                    DropShadow::new(Vector::new(7.0, -5.0), Color::from_rgba(0.0, 0.5, 0.0, 0.8))
                        .with_blur(Length::px(2.0)),
                ),
                Filter::Invert(0.3),
                Filter::Saturate(1.5),
            ]),
        ),
    ]
}

const WINDOW: Size = Size::new(100.0, 100.0);

/// The pane: 80 px square, 10 px from the window's corner.
const PANE: (f32, f32) = (10.0, 80.0);

/// The source, a 40 px square of translucent red with a blue stripe, at
/// `(at, at)`: translucent so that its interior, like the spill, is
/// composited from translucent texels (where two composite routes can
/// round apart).
///
/// The whole part of `at` is layout (padding), the fraction a translation
/// of the composite: a cached widget snaps its layout origin to whole
/// device pixels (`PixelSnap::LayoutOnly`, the default: padding 20.25 drew
/// as 20, 20.5 as 21, takeover 37's probe), so only a transform places the
/// source's texels off the device lattice (D84).
fn source_at(source: &TextureCache, at: f32) -> El<'static> {
    let whole = at.floor();
    container(
        cached(
            source.clone(),
            row![
                shape()
                    .width(30.0)
                    .height(40.0)
                    .fill(Color::from_rgba(1.0, 0.0, 0.0, 0.6)),
                shape()
                    .width(10.0)
                    .height(40.0)
                    .fill(Color::from_rgba(0.0, 0.0, 1.0, 0.8)),
            ],
        )
        .transform(TransformList::new().translate(at - whole, at - whole))
        .transform_origin(TransformOrigin::TOP_LEFT)
        // Explicit: the automatic tier is `Snap` on a CPU adapter
        // (llvmpipe, `filter::auto`), which puts the composite on whole
        // pixels (D92).
        .filter_quality(FilterQuality::Bilinear),
    )
    .padding(Padding {
        top: whole,
        left: whole,
        ..Padding::ZERO
    })
    .width(WINDOW.width)
    .height(WINDOW.height)
    .into()
}

/// Glass over the source: `frosted`, with `corners` and `opacity`.
fn glass(
    source: &TextureCache,
    at: f32,
    (radius, chain): (f32, FilterList),
    corners: f32,
    opacity: f32,
) -> El<'static> {
    stack![
        source_at(source, at),
        container(fixture_glass(
            source,
            iced_texture_cache::Frost {
                radius,
                corners: corners.into(),
                filter: chain
            },
            opacity,
            Size::new(PANE.1, PANE.1),
        ))
        .padding(PANE.0)
    ]
    .into()
}

/// What makes a layer's named read take the pane's grid path.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Feature {
    /// None: the layer is read as glass.
    Plain,
    /// Rounded corners (a group, D6).
    Corners(f32),
    /// Translucent (a group, D6).
    Opacity(f32),
    /// A member layer, 6 px square at the pane's centre (a group, D6).
    Member,
}

/// A layer reading the source (`Backdrop::of`) with the same chain.
fn pane(
    source: &TextureCache,
    at: f32,
    (radius, chain): (f32, FilterList),
    feature: Feature,
) -> El<'static> {
    let mut list = vec![Filter::Blur(Length::px(radius))];
    list.extend(chain.filters().iter().copied());
    let content: El<'static> = if feature == Feature::Member {
        stack![
            shape()
                .width(PANE.1)
                .height(PANE.1)
                .fill(Color::TRANSPARENT),
            container(cached(
                TextureCache::new(),
                shape().width(6.0).height(6.0).fill(Color::BLACK)
            ))
            .padding(37.0)
        ]
        .into()
    } else {
        shape()
            .width(PANE.1)
            .height(PANE.1)
            .fill(Color::TRANSPARENT)
            .into()
    };
    let (corners, opacity) = match feature {
        Feature::Corners(corners) => (corners, 1.0),
        Feature::Opacity(opacity) => (0.0, opacity),
        Feature::Plain | Feature::Member => (0.0, 1.0),
    };
    stack![
        source_at(source, at),
        container(
            layer(content)
                .filter_quality(FilterQuality::Bilinear)
                .border_radius(corners)
                .opacity(opacity)
                .backdrop_filter(FilterList::new(list))
                .backdrop(Backdrop::of(source.clone()))
        )
        .padding(PANE.0)
    ]
    .into()
}

/// The worst channel difference of `a` from `b` over the pixels `keep`
/// selects (by window pixel), and how many pixels differ there.
fn compare(a: &[u8], b: &[u8], keep: impl Fn(usize, usize) -> bool) -> (u8, usize) {
    let width = WINDOW.width as usize;
    let mut worst = (0, 0);
    for (index, (pa, pb)) in a.chunks(4).zip(b.chunks(4)).enumerate() {
        if !keep(index % width, index / width) {
            continue;
        }
        let diff = pixel_diff(pa, pb);
        worst.0 = worst.0.max(diff);
        worst.1 += usize::from(diff > 0);
    }
    worst
}

/// Pixels past the source's 40 px square at `at` that differ from the
/// page (white): the spill drawn.
fn spill(picture: &[u8], at: f32) -> usize {
    let width = WINDOW.width as usize;
    picture
        .chunks(4)
        .enumerate()
        .filter(|(index, pixel)| {
            let (x, y) = ((index % width) as f32, (index / width) as f32);
            let inside = x + 1.0 > at && x < at + 40.0 && y + 1.0 > at && y < at + 40.0;
            !inside && pixel[..3] != [255, 255, 255]
        })
        .count()
}

/// Whether `(x, y)` lies in a corner square of `side` px of the pane.
fn in_corner(x: usize, y: usize, side: f32) -> bool {
    let (start, end) = (PANE.0 as usize, (PANE.0 + PANE.1) as usize);
    let side = side.ceil() as usize;
    let near = |v: usize| (start..start + side).contains(&v) || (end - side..end).contains(&v);
    near(x) && near(y)
}

/// Whether `(x, y)` lies in the member's square, grown by a pixel.
fn in_member(x: usize, y: usize) -> bool {
    let start = (PANE.0 + 37.0) as usize - 1;
    (start..start + 8).contains(&x) && (start..start + 8).contains(&y)
}

/// Whether `(x, y)` lies over the source's square at `at`, grown by `by`.
fn over_source(x: usize, y: usize, at: f32, by: f32) -> bool {
    let (x, y) = (x as f32 + 0.5, y as f32 + 0.5);
    x > at - by && x < at + 40.0 + by && y > at - by && y < at + 40.0 + by
}

/// Glass (`frosted`) against a layer's named read for every chain and
/// feature, the source at `positions`: byte for byte, outside what the
/// feature changes, at every position (D91: strict; D13's "past the source
/// at most what the interior differs" rule is gone).
///
/// - At a whole position, the two read the same texels with the same
///   arithmetic (the source's grid is the pane's, and both anchor a blur's
///   reductions at the device lattice's origin, D57.0): byte for byte,
///   outside what the feature changes — the corners' squares (each path
///   cuts its arcs its own way: glass ramps across a device pixel, the
///   group takes the exact area) and the member's square. A translucent
///   group's surface is the filtered backdrop stored once (an identity
///   composite never rounds) and its opacity applies once, in the
///   composite reading it, as glass applies it to its derivative (D57):
///   byte for byte too.
/// - At a fractional position both paths still read and filter in the
///   pane's lattice by the canonical order (D56). The pixels agree byte
///   for byte and the immutable named source is filtered once across the
///   settled frames. Before D56 glass filtered in the source's grid and
///   resampled the result (D84), which changed the stored pixels.
fn assert_glass_agrees_with_the_grid(renderer: fn() -> Renderer, positions: &[f32]) {
    use iced_texture_cache::TextureRenderer as _;
    use iced_texture_cache::testing::{
        canonical_software_backdrop_filter_runs, named_gpu_filter_runs,
    };

    let _runs = CompositionRuns::select(true);
    let mut failures = Vec::new();
    for (name, radius, chain) in chains() {
        for &at in positions {
            let whole = at.fract() == 0.0;
            if !whole {
                // The placement is fractional: the source alone draws
                // otherwise than at either whole neighbour (D84: padding
                // was snapped to whole pixels, so no case here was).
                let alone = |at: f32| {
                    let source = TextureCache::new();
                    shot(&mut renderer(), || source_at(&source, at), WINDOW)
                };
                let here = alone(at);
                for neighbour in [at.floor(), at.ceil()] {
                    assert_ne!(
                        here,
                        alone(neighbour),
                        "the source at {at} draws as at {neighbour}: not a fractional placement"
                    );
                }
            }
            for feature in [
                Feature::Plain,
                Feature::Corners(12.0),
                Feature::Opacity(0.5),
                Feature::Member,
            ] {
                let (corners, opacity) = match feature {
                    Feature::Corners(corners) => (corners, 1.0),
                    Feature::Opacity(opacity) => (0.0, opacity),
                    Feature::Plain | Feature::Member => (0.0, 1.0),
                };
                let source = TextureCache::new();
                let mut glass_renderer = renderer();
                let filter_runs = if glass_renderer.backend() == iced_texture_cache::Backend::Wgpu {
                    named_gpu_filter_runs
                } else {
                    canonical_software_backdrop_filter_runs
                };
                let built = filter_runs();
                let want = shot(
                    &mut glass_renderer,
                    || glass(&source, at, (radius, chain.clone()), corners, opacity),
                    WINDOW,
                );
                // The immutable named backdrop is filtered once over the
                // settled frames, including when its source is off lattice.
                if !whole {
                    assert_eq!(
                        filter_runs() - built,
                        1,
                        "{name} at {at}: one filter execution over three frames"
                    );
                }
                let source = TextureCache::new();
                let got = shot(
                    &mut renderer(),
                    || pane(&source, at, (radius, chain.clone()), feature),
                    WINDOW,
                );
                let excluded = |x: usize, y: usize| match feature {
                    Feature::Corners(side) => in_corner(x, y, side),
                    Feature::Member => in_member(x, y),
                    Feature::Plain | Feature::Opacity(_) => false,
                };
                let past = compare(&got, &want, |x, y| {
                    !excluded(x, y) && !over_source(x, y, at, 2.0)
                });
                let interior = compare(&got, &want, |x, y| {
                    !excluded(x, y) && over_source(x, y, at, -2.0)
                });
                let all = compare(&got, &want, |x, y| !excluded(x, y));
                println!(
                    "D13 {name} at {at} {feature:?}: glass vs grid: all {all:?}, interior \
                     {interior:?}, past the source {past:?}; spill drawn: glass {}, grid {}",
                    spill(&want, at),
                    spill(&got, at),
                );
                assert!(spill(&want, at) > 0, "{name} at {at}: glass's spill");
                assert!(spill(&got, at) > 0, "{name} at {at}: the grid's spill");
                // Byte for byte outside what the feature cuts its own way
                // (a group's surface is the backdrop stored once, D57).
                if all.0 != 0 {
                    failures.push(format!(
                        "{name} at {at} {feature:?}: glass and the grid differ by {all:?} \
                         (interior {interior:?}, past the source {past:?})"
                    ));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The source's positions: whole, and fractional (`source_at`).
const WHOLE: [f32; 1] = [20.0];
const FRACTIONAL: [f32; 3] = [20.25, 20.5, 19.7];

/// A source 1 100 × 60 px (wider than a forced tile, and than the largest
/// glass cell's input, 1 024), at `(20, 20)` in a 1 200 × 100 window, glass
/// over all of it and past it.
fn wide(source: &TextureCache, radius: f32, chain: FilterList) -> El<'static> {
    wide_at(source, radius, chain, 0.0, WIDE.width - 20.0)
}

/// [`wide`], the source moved by `by` (a translation of its composite: off
/// the device lattice when fractional), the pane `pane` px wide.
fn wide_at(
    source: &TextureCache,
    radius: f32,
    chain: FilterList,
    by: f32,
    pane: f32,
) -> El<'static> {
    let layer = cached(
        source.clone(),
        column![
            row![
                shape().width(550.0).height(30.0).fill(RED),
                shape().width(550.0).height(30.0).fill(BLUE),
            ],
            row![
                shape().width(400.0).height(30.0).fill(BLUE),
                shape().width(700.0).height(30.0).fill(RED),
            ],
        ],
    );
    // Moved: explicitly bilinear (the automatic tier is `Snap` on a CPU
    // adapter, which puts the composite on whole pixels, D92).
    let layer: El<'static> = if by == 0.0 {
        layer.into()
    } else {
        layer
            .transform(TransformList::new().translate(by, by))
            .transform_origin(TransformOrigin::TOP_LEFT)
            .filter_quality(FilterQuality::Bilinear)
            .into()
    };
    stack![
        container(layer)
            .padding(20.0)
            .width(WIDE.width)
            .height(WIDE.height),
        container(fixture_glass(
            source,
            iced_texture_cache::Frost {
                radius,
                corners: 0.0.into(),
                filter: chain
            },
            1.0,
            Size::new(pane, 90.0),
        ))
        .padding(5.0)
    ]
    .into()
}

const WIDE: Size = Size::new(1200.0, 100.0);

/// The wide scene's spill: pixels outside the source's rectangle that are
/// not the page.
fn wide_spill(picture: &[u8]) -> usize {
    picture
        .chunks(4)
        .enumerate()
        .filter(|(index, pixel)| {
            let (x, y) = (index % 1200, index / 1200);
            let inside = (20..1120).contains(&x) && (20..80).contains(&y);
            !inside && pixel[..3] != [255, 255, 255]
        })
        .count()
}

/// The same layer read in cells (forced tiles) and in one texture: the same
/// picture, the spill past it included, for every chain.
fn assert_cells_draw_the_spill_as_one_texture_does(renderer: fn() -> Renderer) {
    for (name, radius, chain) in chains() {
        let whole = wide_shot(renderer, radius, &chain);
        force_tiles(true);
        let tiled = wide_shot(renderer, radius, &chain);
        force_tiles(false);
        let diff = compare_wide(&tiled, &whole);
        println!(
            "D13 {name}: cells vs one texture: {diff:?}; spill: one texture {}, cells {}",
            wide_spill(&whole),
            wide_spill(&tiled)
        );
        assert!(wide_spill(&whole) > 0, "{name}: the spill is drawn");
        assert_eq!(diff.0, 0, "{name}: cells, one texture: {diff:?}");
    }
}

/// D56 over a tiled layer (finish pass GLASS): the wide layer moved off the
/// device lattice, read in tiles (forced) and in one texture: the same
/// picture, byte for byte, for every chain, and over the tiles a canonical
/// derivative is made (no cells). Before, the cells filtered in the layer's
/// texel grid and resampled (the old order), as one texture no longer does.
/// The pane is 500 px wide, over the layer's left edge and its first
/// colour boundary: its derivative fits a forced tile (a forced tile's side
/// is what fits one texture then).
fn assert_cells_take_the_canonical_order(renderer: fn() -> Renderer, legacy: bool) {
    let _runs = CompositionRuns::select(!legacy);
    let builds = if legacy {
        canonical_glass_builds
    } else {
        iced_texture_cache::testing::canonical_software_backdrop_filter_runs
    };
    let mut failures = Vec::new();
    for (name, radius, chain) in chains() {
        for by in [0.25_f32, 0.5] {
            let shoot = || {
                let source = TextureCache::new();
                shot(
                    &mut renderer(),
                    || wide_at(&source, radius, chain.clone(), by, 500.0),
                    WIDE,
                )
            };
            let whole = shoot();
            force_tiles(true);
            let built = builds();
            let tiled = shoot();
            let built = builds() - built;
            force_tiles(false);
            let diff = compare_wide(&tiled, &whole);
            println!(
                "D56 {name} moved {by}: cells vs one texture {diff:?}; canonical builds over \
                 the tiles {built}; spill: one texture {}, tiles {}",
                wide_spill(&whole),
                wide_spill(&tiled)
            );
            if diff.0 != 0 || built == 0 || wide_spill(&tiled) == 0 {
                failures.push(format!(
                    "{name} moved {by}: {diff:?}, canonical builds {built}"
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn cells_take_the_canonical_order() {
    assert_cells_take_the_canonical_order(headless_tiny_skia, true);
}

/// The graph path preserves all four fractional chain/translation cases
/// covered by the legacy canonical-derivative counter test.
#[test]
fn composition_runs_keep_the_canonical_order_over_cells() {
    assert_cells_take_the_canonical_order(headless_tiny_skia, false);
}

#[test]
fn composition_runs_preserve_an_oversized_derivative() {
    assert_an_oversized_derivative_is_read_in_cells(headless_tiny_skia, false);
}

#[test]
fn composition_runs_preserve_an_oversized_raw_texture() {
    assert_an_oversized_texture_is_read_in_cells(headless_tiny_skia, false);
}

/// The wide scene, from scratch.
fn wide_shot(renderer: fn() -> Renderer, radius: f32, chain: &FilterList) -> Vec<u8> {
    let source = TextureCache::new();
    shot(
        &mut renderer(),
        || wide(&source, radius, chain.clone()),
        WIDE,
    )
}

/// A derivative larger than one texture where its source fits (a simulated
/// limit of 1 120 texels: the source's texture is 1 104 wide with its
/// bleed, its derivative wider by the chain's reach; every cell's input,
/// at most 1 024, fits): read in cells, the picture equals the one drawn
/// without the limit.
fn assert_an_oversized_derivative_is_read_in_cells(renderer: fn() -> Renderer, legacy: bool) {
    let _runs = CompositionRuns::select(!legacy);
    for (name, radius, chain) in chains() {
        let before = glass_records();
        let fits = wide_shot(renderer, radius, &chain);
        if legacy {
            assert_eq!(glass_records(), before, "{name}: fitting, no cells");
        }
        let filtered = iced_texture_cache::testing::canonical_software_backdrop_filter_runs();
        simulate_max_texture_size(Some(1120));
        let limited = wide_shot(renderer, radius, &chain);
        simulate_max_texture_size(None);
        if legacy {
            assert!(glass_records() > before, "{name}: oversized, in cells");
        } else {
            assert!(
                iced_texture_cache::testing::canonical_software_backdrop_filter_runs() > filtered,
                "{name}: oversized composition run executes its filter"
            );
        }
        let diff = compare_wide(&limited, &fits);
        println!(
            "D13 {name}: oversized derivative (cells) vs fitting: {diff:?}; spill {}",
            wide_spill(&limited)
        );
        assert!(wide_spill(&limited) > 0, "{name}: the spill is drawn");
        assert_eq!(diff.0, 0, "{name}: oversized, fitting: {diff:?}");
    }
}

/// A texture no layer draws: a widget recording `cache` itself (the wide
/// scene's two rows of red and blue, 1 100 × 60, no bleed) and compositing
/// it with `TextureRenderer::draw_cached`.
struct Raw(TextureCache);

impl iced::advanced::Widget<(), iced::Theme, Renderer> for Raw {
    fn size(&self) -> Size<iced::Length> {
        Size::new(iced::Length::Fixed(1100.0), iced::Length::Fixed(60.0))
    }

    fn layout(
        &mut self,
        _tree: &mut iced::advanced::widget::Tree,
        _renderer: &Renderer,
        limits: &iced::advanced::layout::Limits,
    ) -> iced::advanced::layout::Node {
        iced::advanced::layout::atomic(limits, 1100.0, 60.0)
    }

    fn draw(
        &self,
        _tree: &iced::advanced::widget::Tree,
        renderer: &mut Renderer,
        _theme: &iced::Theme,
        _style: &renderer::Style,
        layout: iced::advanced::Layout<'_>,
        _cursor: mouse::Cursor,
        viewport: &Rectangle,
    ) {
        use iced::advanced::Renderer as _;
        use iced_texture_cache::TextureRenderer as _;
        let bounds = layout.bounds();
        let quad = |r: &mut Renderer, x: f32, y: f32, width: f32, color: Color| {
            r.fill_quad(
                iced::advanced::renderer::Quad {
                    bounds: Rectangle::new(iced::Point::new(x, y), Size::new(width, 30.0)),
                    ..Default::default()
                },
                color,
            );
        };
        let _ = renderer.record(&self.0, Size::new(1100, 60), 1.0, |r| {
            quad(r, 0.0, 0.0, 550.0, RED);
            quad(r, 550.0, 0.0, 550.0, BLUE);
            quad(r, 0.0, 30.0, 400.0, BLUE);
            quad(r, 400.0, 30.0, 700.0, RED);
        });
        renderer.draw_cached(
            &self.0,
            bounds,
            bounds,
            *viewport,
            iced_texture_cache::Composite::new(FilterQuality::Bilinear),
        );
    }
}

/// [`wide`] with its source a texture no layer draws ([`Raw`]).
fn wide_raw(source: &TextureCache, radius: f32, chain: FilterList) -> El<'static> {
    stack![
        container(El::new(Raw(source.clone())))
            .padding(20.0)
            .width(WIDE.width)
            .height(WIDE.height),
        container(fixture_glass(
            source,
            iced_texture_cache::Frost {
                radius,
                corners: 0.0.into(),
                filter: chain
            },
            1.0,
            Size::new(WIDE.width - 20.0, 90.0),
        ))
        .padding(5.0)
    ]
    .into()
}

/// The oversized derivative of a texture no layer draws (takeover 9 left
/// it undrawn, logged): read in cells of the texture itself, the picture
/// equals the one drawn without the limit, its spill included.
fn assert_an_oversized_texture_is_read_in_cells(renderer: fn() -> Renderer, legacy: bool) {
    let _runs = CompositionRuns::select(!legacy);
    for (name, radius, chain) in chains() {
        let shot_of = |renderer: fn() -> Renderer| {
            let source = TextureCache::new();
            shot(
                &mut renderer(),
                || wide_raw(&source, radius, chain.clone()),
                WIDE,
            )
        };
        let before = glass_records();
        let fits = shot_of(renderer);
        if legacy {
            assert_eq!(glass_records(), before, "{name}: fitting, no cells");
        }
        let filtered = iced_texture_cache::testing::canonical_software_backdrop_filter_runs();
        simulate_max_texture_size(Some(1120));
        let limited = shot_of(renderer);
        simulate_max_texture_size(None);
        let diff = compare_wide(&limited, &fits);
        println!(
            "oversized texture {name}: cells vs fitting: {diff:?}; spill {} (fitting {}); \
             cells recorded {}",
            wide_spill(&limited),
            wide_spill(&fits),
            glass_records() - before
        );
        if legacy {
            assert!(glass_records() > before, "{name}: oversized, in cells");
        } else {
            assert!(
                iced_texture_cache::testing::canonical_software_backdrop_filter_runs() > filtered,
                "{name}: oversized composition run executes its filter"
            );
        }
        assert!(wide_spill(&limited) > 0, "{name}: the spill is drawn");
        assert_eq!(diff.0, 0, "{name}: oversized, fitting: {diff:?}");
    }
}

#[test]
fn an_oversized_texture_is_read_in_cells() {
    assert_an_oversized_texture_is_read_in_cells(headless_tiny_skia, true);
}

fn compare_wide(a: &[u8], b: &[u8]) -> (u8, usize) {
    let mut worst = (0, 0);
    for (pa, pb) in a.chunks(4).zip(b.chunks(4)) {
        let diff = pixel_diff(pa, pb);
        worst.0 = worst.0.max(diff);
        worst.1 += usize::from(diff > 0);
    }
    worst
}

/// The largest channel difference of two pixels.
fn pixel_diff(a: &[u8], b: &[u8]) -> u8 {
    a.iter()
        .zip(b)
        .map(|(x, y)| x.abs_diff(*y))
        .max()
        .unwrap_or(0)
}

#[test]
fn glass_agrees_with_the_grid() {
    assert_glass_agrees_with_the_grid(headless_tiny_skia, &WHOLE);
}

/// D56: green since canonical glass (it was RED: D84, D91).
#[test]
fn glass_off_the_lattice_agrees_with_the_grid() {
    assert_glass_agrees_with_the_grid(headless_tiny_skia, &FRACTIONAL);
}

/// The window's corner squares a [`grouped`] wrapper's corners cut.
const WRAP_CORNER: f32 = 4.0;

/// `pane` (the glass, or the layer reading the source) inside a group the
/// size of the window: a layer with corners, which records what it holds
/// into its group surface, so glass is drawn inside a recording (assumption
/// G5). Its corners lie in the window's corners, far from the pane.
fn grouped(pane: El<'static>) -> El<'static> {
    layer(container(pane).width(WINDOW.width).height(WINDOW.height))
        .border_radius(WRAP_CORNER)
        .into()
}

/// D56 inside a recording (assumption G5, review round GLASS): a pane of
/// glass drawn into a group surface, against the layer's named read drawn
/// there too, the source at whole and fractional positions, every chain:
/// byte for byte outside the wrapper's corners.
///
/// Green since the finish pass (GLASS, G5). It was RED (review round GLASS,
/// `rvg/ff7-g5-group.log`, 19–139 steps over ~4 000 px, both backends):
/// glass drawn into a recording was placed as if the recording were the
/// window, kept the old order, and was drawn only when the recording was
/// first made, before it was placed. Now it is sampled into the
/// recording's grid through the recording's placement (`node::glass`), and
/// a recording holding glass records again once what it read changes or
/// becomes placeable.
fn assert_glass_in_a_group_agrees_with_the_grid(renderer: fn() -> Renderer) {
    let mut failures = Vec::new();
    for (name, radius, chain) in chains() {
        for at in [WHOLE[0], FRACTIONAL[0], FRACTIONAL[1], FRACTIONAL[2]] {
            // The pane alone in the group (the source drawn in the window),
            // or the source in the group with it.
            for with_source in [false, true] {
                let wrap = |source: &TextureCache, pane: El<'static>| -> El<'static> {
                    if with_source {
                        grouped(stack![source_at(source, at), pane].into())
                    } else {
                        stack![source_at(source, at), grouped(pane)].into()
                    }
                };
                let source = TextureCache::new();
                let want = shot(
                    &mut renderer(),
                    || {
                        let frosted: El<'static> = frosted(source.clone())
                            .radius(radius)
                            .filter(chain.clone())
                            .width(PANE.1)
                            .height(PANE.1)
                            .into();
                        // With the source in the group, the pane is a layer
                        // as the grid's pane is: a layer's members are
                        // composited after its own plane (README, "Layers
                        // and members"), so `frosted` as the group's own
                        // content would lie under the source. Its glass is
                        // then drawn into that layer's recording, inside
                        // the group's.
                        let pane = if with_source {
                            layer(frosted).into()
                        } else {
                            frosted
                        };
                        wrap(&source, container(pane).padding(PANE.0).into())
                    },
                    WINDOW,
                );
                let source = TextureCache::new();
                let got = shot(
                    &mut renderer(),
                    || {
                        let mut list = vec![Filter::Blur(Length::px(radius))];
                        list.extend(chain.filters().iter().copied());
                        let pane = container(
                            layer(
                                shape()
                                    .width(PANE.1)
                                    .height(PANE.1)
                                    .fill(Color::TRANSPARENT),
                            )
                            .filter_quality(FilterQuality::Bilinear)
                            .backdrop_filter(FilterList::new(list))
                            .backdrop(Backdrop::of(source.clone())),
                        )
                        .padding(PANE.0)
                        .into();
                        wrap(&source, pane)
                    },
                    WINDOW,
                );
                check_in_group(&mut failures, name, at, with_source, &got, &want);
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// One case of [`assert_glass_in_a_group_agrees_with_the_grid`].
fn check_in_group(
    failures: &mut Vec<String>,
    name: &str,
    at: f32,
    with_source: bool,
    got: &[u8],
    want: &[u8],
) {
    {
        {
            let all = compare(got, want, |x, y| {
                let near = |v: usize| {
                    v < WRAP_CORNER as usize || v >= WINDOW.width as usize - WRAP_CORNER as usize
                };
                !(near(x) && near(y))
            });
            let (glass, grid) = (spill(want, at), spill(got, at));
            println!(
                "G5 {name} at {at}, source in the group {with_source}: glass vs grid {all:?}; \
                 spill drawn: glass {glass}, grid {grid}"
            );
            if glass == 0 || grid == 0 || all.0 != 0 {
                failures.push(format!(
                    "{name} at {at}, source in the group {with_source}: differ by {all:?}, \
                     spill glass {glass} grid {grid}"
                ));
            }
        }
    }
}

#[test]
fn glass_in_a_group_agrees_with_the_grid() {
    assert_glass_in_a_group_agrees_with_the_grid(headless_tiny_skia);
}

/// G5 at scales 1.25 and 2: [`assert_glass_in_a_group_agrees_with_the_grid`]'s
/// scenes (the blur), the source at a whole and a fractional position.
/// Compare outside the scaled wrapper corners. The nested frosted widget
/// samples into an additional layer recording. At 1.25× with the source at
/// 20.25, its RGBA8 result can round one level away from the grid at the
/// listed interior pixels. Every other compared pixel must agree exactly.
/// Fail-first (finish pass GLASS, `rvg/f20-scale-dbg.log`): glass in the
/// group's own record differed from the grid, and from the same pane bare,
/// by 1 step over 32 px at 1.25 — its blur's reductions were anchored at
/// the recording's corner, 3 device px off the window's lattice
/// (`glass::lattice_shift`).
fn assert_glass_in_a_group_agrees_at_every_scale(
    renderer: fn() -> Renderer,
    rounding_pixels: &[(usize, usize)],
) {
    let mut failures = Vec::new();
    let radius = 6.0;
    for scale in [1.25_f32, 2.0] {
        for at in [WHOLE[0], FRACTIONAL[0]] {
            for with_source in [false, true] {
                let wrap = move |source: &TextureCache, pane: El<'static>| -> El<'static> {
                    if with_source {
                        grouped(stack![source_at(source, at), pane].into())
                    } else {
                        stack![source_at(source, at), grouped(pane)].into()
                    }
                };
                let source = TextureCache::new();
                let want = shot_at(
                    renderer,
                    || {
                        let frosted: El<'static> = frosted(source.clone())
                            .radius(radius)
                            .width(PANE.1)
                            .height(PANE.1)
                            .into();
                        let pane = if with_source {
                            layer(frosted).into()
                        } else {
                            frosted
                        };
                        wrap(&source, container(pane).padding(PANE.0).into())
                    },
                    scale,
                );
                let source = TextureCache::new();
                let got = shot_at(
                    renderer,
                    || {
                        let pane = container(
                            layer(
                                shape()
                                    .width(PANE.1)
                                    .height(PANE.1)
                                    .fill(Color::TRANSPARENT),
                            )
                            .pixel_snap(if with_source {
                                PixelSnap::LayoutOnly
                            } else {
                                PixelSnap::Never
                            })
                            .filter_quality(FilterQuality::Bilinear)
                            .backdrop_filter(FilterList::new([Filter::Blur(Length::px(radius))]))
                            .backdrop(Backdrop::of(source.clone())),
                        )
                        .padding(PANE.0)
                        .into();
                        wrap(&source, pane)
                    },
                    scale,
                );
                let width = (WINDOW.width * scale).round() as usize;
                let corner = (WRAP_CORNER * scale).ceil() as usize;
                let near = |v: usize| v < corner || v >= width - corner;
                assert_eq!(want.len(), width * width * 4);
                assert_eq!(got.len(), want.len());
                let mut worst = (0, 0);
                let mut unexpected = None;
                let pixels = got.as_chunks::<4>().0.iter().zip(want.as_chunks::<4>().0);
                for (index, (a, b)) in pixels.enumerate() {
                    let (x, y) = (index % width, index / width);
                    if a == b || (near(x) && near(y)) {
                        continue;
                    }
                    let diff = pixel_diff(a, b);
                    worst = (worst.0.max(diff), worst.1 + 1);
                    let allowed = scale == 1.25
                        && at == 20.25
                        && with_source
                        && a[3] == b[3]
                        && diff == 1
                        && rounding_pixels.contains(&(x, y));
                    if !allowed {
                        unexpected.get_or_insert((x, y, diff));
                    }
                }
                let drawn = want.chunks(4).filter(|p| p[..3] != [255, 255, 255]).count();
                println!(
                    "G5 at scale {scale}, {at}, source in the group {with_source}: glass vs grid \
                     {worst:?}, glass drew {drawn} px"
                );
                if unexpected.is_some() || drawn == 0 {
                    failures.push(format!(
                        "scale {scale}, {at}, source in the group {with_source}: {worst:?}, first unexpected {unexpected:?}, glass drew {drawn} px"
                    ));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn glass_in_a_group_agrees_at_every_scale() {
    let _runs = CompositionRuns::select(true);
    assert_glass_in_a_group_agrees_at_every_scale(headless_tiny_skia, &[(62, 64)]);
}

/// D77 at the allocation/provenance boundary. The pane's authored top is
/// 10 logical pixels, hence 12.5 device pixels at scale 1.25: device row 12
/// is exactly half covered. An opaque-white source is filtered to opaque
/// black, so the independently expected encoded-area fold is black over half
/// the cell and the source's already-painted white over the other half:
/// `[128,128,128,255]`.
///
/// The second scene adds a genuine ancestor clip at 10.25 logical pixels =
/// 12.8125 device pixels. It must remain semantic while the coincident
/// recording viewport does not: row 12 has red coverage 13/16, leaving
/// white 3/16, whose exact byte is round(255*3/16)=48; row 13 is white.
#[test]
fn nested_frosted_keeps_half_area_but_respects_fractional_authored_clip() {
    use iced_animate::filter::Filter;

    let _runs = CompositionRuns::select(true);
    let source = TextureCache::new();
    let source_plane = |source: &TextureCache| -> El<'static> {
        cached(
            source.clone(),
            shape().width(100.0).height(100.0).fill(Color::WHITE),
        )
        .into()
    };
    let pane = |source: &TextureCache| -> El<'static> {
        frosted(source.clone())
            .radius(0.0)
            .filter(Filter::Brightness(0.0))
            .width(80.0)
            .height(80.0)
            .into()
    };

    let half = shot_at(
        headless_tiny_skia,
        || {
            stack![
                source_plane(&source),
                grouped(container(pane(&source)).padding(PANE.0).into()),
            ]
            .into()
        },
        1.25,
    );
    let width = 125;
    let at = |bytes: &[u8], x: usize, y: usize| {
        <[u8; 4]>::try_from(&bytes[(y * width + x) * 4..(y * width + x + 1) * 4]).unwrap()
    };
    assert_eq!(at(&half, 62, 11), [255, 255, 255, 255]);
    assert_eq!(at(&half, 62, 12), [128, 128, 128, 255]);
    assert_eq!(at(&half, 62, 13), [0, 0, 0, 255]);

    let source = TextureCache::new();
    let clipped = shot_at(
        headless_tiny_skia,
        || {
            let hidden = || {
                scrollable::Scrollbar::new()
                    .with_width(0)
                    .with_scroller_width(0)
            };
            // Keep the pane's full 100x100 layout under an independently
            // short ancestor clip. A Stack would constrain its second child
            // to the first child's 10.25-pixel height, making the pane edge
            // and ancestor edge coincident and legitimately multiplying two
            // distinct authored coverages.
            let full = scrollable(grouped(pane(&source))).direction(scrollable::Direction::Both {
                vertical: hidden(),
                horizontal: hidden(),
            });
            let clipped: El<'static> = container(full).width(100.0).height(10.25).clip(true).into();
            stack![source_plane(&source), clipped].into()
        },
        1.25,
    );
    assert_eq!(at(&clipped, 62, 12), [48, 48, 48, 255]);
    assert_eq!(at(&clipped, 62, 13), [255, 255, 255, 255]);
}

/// `frames` frames of `root(frame)`, each read back, with the records that
/// refreshed layer textures or group surfaces in each.
fn shots(
    renderer: &mut Renderer,
    root: impl Fn(u64) -> El<'static>,
    frames: u64,
) -> Vec<(Vec<u8>, u64)> {
    let mut cache = user_interface::Cache::default();
    let mut out = Vec::new();
    let records = || discovery_counts().texture_records + group_surface_records();
    for frame in 0..frames {
        let before = records();
        let mut ui: UserInterface<'_, (), iced::Theme, Renderer> =
            UserInterface::build(root(frame), WINDOW, cache, renderer);
        let now = Instant::now() + Duration::from_millis(16 * (frame + 1));
        let _ = ui.update(
            &[Event::Window(window::Event::RedrawRequested(now))],
            mouse::Cursor::Unavailable,
            renderer,
            &mut clipboard::Null,
            &mut Vec::new(),
        );
        renderer.reset(Rectangle::with_size(WINDOW));
        ui.draw(
            renderer,
            &iced::Theme::Light,
            &renderer::Style {
                text_color: Color::BLACK,
            },
            mouse::Cursor::Unavailable,
        );
        cache = ui.into_cache();
        let picture = renderer.screenshot(
            Size::new(WINDOW.width as u32, WINDOW.height as u32),
            1.0,
            Color::WHITE,
        );
        out.push((picture, records() - before));
    }
    out
}

/// GATE's GL-R4 (finish pass GLASS): a canonical derivative whose build
/// fails (its filter run refused, `canonical_glass_fail_filter`) is not
/// tried again every frame while what it reads is unchanged: one attempt
/// over five still frames (it was one a frame), the store's derivative
/// drawn meanwhile, and tried again once the hook is off and the source
/// changes.
#[test]
fn a_failed_derivative_is_not_tried_every_frame() {
    use iced_texture_cache::testing::{canonical_glass_attempts, canonical_glass_fail_filter};

    // This failure hook and its attempt count belong to the legacy derivative.
    let _runs = CompositionRuns::select(false);
    let source = TextureCache::new();
    let (radius, chain) = (6.0, FilterList::none());
    let mut renderer = headless_tiny_skia();
    let root = |frame: u64| {
        // Moved at frame 5: what the derivative reads changes.
        let at = if frame < 5 { 20.25 } else { 20.5 };
        glass(&source, at, (radius, chain.clone()), 0.0, 1.0)
    };
    canonical_glass_fail_filter(true);
    let before = canonical_glass_attempts();
    let failing = shots(&mut renderer, root, 5);
    let tried = canonical_glass_attempts() - before;
    canonical_glass_fail_filter(false);
    let drawn = spill(&failing[4].0, 20.25);
    println!("GL-R4: attempts over five still frames {tried}; spill drawn {drawn}");
    assert_eq!(
        tried, 1,
        "a failed build is tried once while its input holds"
    );
    assert!(drawn > 0, "the store's derivative is drawn meanwhile");
    let before = canonical_glass_attempts();
    let _ = shots(&mut renderer, root, 7);
    assert!(
        canonical_glass_attempts() > before,
        "tried again once what it reads changes"
    );
}

/// The source's place in [`assert_glass_in_a_group_follows_and_settles`]:
/// moved by a translation at frame [`MOVED_AT`].
fn moving(frame: u64) -> f32 {
    if frame < MOVED_AT { 20.25 } else { 20.75 }
}

const MOVED_AT: u64 = 4;
const FRAMES: u64 = 9;

/// A retained pane reads the previous completed frame's source placement,
/// whether its source is inside or outside the group. At the next boundary
/// it matches a fresh pane built at the final pose, then reuses its recording.
fn assert_glass_in_a_group_follows_and_settles(renderer: fn() -> Renderer) {
    let mut failures = Vec::new();
    let radius = 6.0;
    for with_source in [false, true] {
        let wrap = move |source: &TextureCache, frame: u64, pane: El<'static>| -> El<'static> {
            if with_source {
                grouped(stack![source_at(source, moving(frame)), pane].into())
            } else {
                stack![source_at(source, moving(frame)), grouped(pane)].into()
            }
        };
        let glass_scene = |source: &TextureCache, frame| {
            let frosted: El<'static> = frosted(source.clone())
                .radius(radius)
                .width(PANE.1)
                .height(PANE.1)
                .into();
            let pane = if with_source {
                layer(frosted).into()
            } else {
                frosted
            };
            wrap(source, frame, container(pane).padding(PANE.0).into())
        };
        let source = TextureCache::new();
        let glass = shots(&mut renderer(), |frame| glass_scene(&source, frame), FRAMES);
        let source = TextureCache::new();
        let fresh = shots(&mut renderer(), |_| glass_scene(&source, MOVED_AT), 3);
        let final_pose = &fresh.last().unwrap().0;
        let source = TextureCache::new();
        let grid = shots(
            &mut renderer(),
            |frame| {
                let pane = container(
                    layer(
                        shape()
                            .width(PANE.1)
                            .height(PANE.1)
                            .fill(Color::TRANSPARENT),
                    )
                    .filter_quality(FilterQuality::Bilinear)
                    .backdrop_filter(FilterList::new([Filter::Blur(Length::px(radius))]))
                    .backdrop(Backdrop::of(source.clone())),
                )
                .padding(PANE.0)
                .into();
                wrap(&source, frame, pane)
            },
            FRAMES,
        );
        let records: Vec<u64> = glass.iter().map(|(_, records)| *records).collect();
        println!("G5 moving, source in the group {with_source}: glass records {records:?}");
        let at = MOVED_AT as usize;
        assert_ne!(
            compare(&glass[at].0, final_pose, |_, _| true).0,
            0,
            "source in the group {with_source}: the move frame still reads the previous snapshot"
        );
        for (picture, _) in &glass[at + 1..] {
            assert_eq!(
                compare(picture, final_pose, |_, _| true),
                (0, 0),
                "source in the group {with_source}: retained glass differs from the fresh final pose"
            );
        }
        for frame in 2..FRAMES {
            let all = compare(&glass[frame as usize].0, &grid[frame as usize].0, |x, y| {
                let near = |v: usize| {
                    v < WRAP_CORNER as usize || v >= WINDOW.width as usize - WRAP_CORNER as usize
                };
                !(near(x) && near(y))
            });
            let first = first_group_difference(&glass[frame as usize].0, &grid[frame as usize].0);
            println!(
                "G5 moving, source in the group {with_source}, frame {frame}: {all:?}, first {first:?}"
            );
            if all.0 != 0 {
                failures.push(format!(
                    "source in the group {with_source}, frame {frame}: glass and the grid \
                     differ by {all:?}"
                ));
            }
        }
        if records[(FRAMES - 3) as usize..]
            .iter()
            .any(|records| *records != 0)
        {
            failures.push(format!(
                "source in the group {with_source}: glass recorded again at rest {records:?}"
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn glass_in_a_group_follows_and_settles() {
    let _runs = CompositionRuns::select(true);
    assert_glass_in_a_group_follows_and_settles(headless_tiny_skia);
}

/// How the source is placed in [`assert_every_scale_and_kernel`]: moved by a
/// fraction, scaled about its corner, or turned about it (degrees), each
/// after its whole layout place.
#[derive(Debug, Clone, Copy)]
enum Place {
    Moved(f32),
    Scaled(f32),
    Turned(f32),
}

/// The source of [`source_at`], placed by `place` and composited with
/// `quality`, at layout `(20, 20)`.
fn source_placed(source: &TextureCache, place: Place, quality: FilterQuality) -> El<'static> {
    let transform = match place {
        Place::Moved(by) => TransformList::new().translate(by, by),
        Place::Scaled(by) => TransformList::new().scale(by, by),
        Place::Turned(degrees) => TransformList::new().rotate(iced::Degrees(degrees)),
    };
    container(
        cached(
            source.clone(),
            row![
                shape()
                    .width(30.0)
                    .height(40.0)
                    .fill(Color::from_rgba(1.0, 0.0, 0.0, 0.6)),
                shape()
                    .width(10.0)
                    .height(40.0)
                    .fill(Color::from_rgba(0.0, 0.0, 1.0, 0.8)),
            ],
        )
        .transform(transform)
        .transform_origin(TransformOrigin::TOP_LEFT)
        .filter_quality(quality),
    )
    .padding(Padding {
        top: 20.0,
        left: 20.0,
        ..Padding::ZERO
    })
    .width(WINDOW.width)
    .height(WINDOW.height)
    .into()
}

/// Three frames at `scale`, the last read back.
fn shot_at(renderer: fn() -> Renderer, root: impl Fn() -> El<'static>, scale: f32) -> Vec<u8> {
    use iced_texture_cache::{FrameTarget, TextureRenderer as _};
    let mut renderer = renderer();
    let physical = Size::new(
        (WINDOW.width * scale).round() as u32,
        (WINDOW.height * scale).round() as u32,
    );
    let target = FrameTarget::new(physical, scale).expect("valid");
    let mut cache = user_interface::Cache::default();
    let mut out = Vec::new();
    for frame in 0..3_u64 {
        renderer.begin_frame(target).expect("not recording");
        let mut ui: UserInterface<'_, (), iced::Theme, Renderer> =
            UserInterface::build(root(), WINDOW, cache, &mut renderer);
        let now = Instant::now() + Duration::from_millis(16 * (frame + 1));
        let _ = ui.update(
            &[Event::Window(window::Event::RedrawRequested(now))],
            mouse::Cursor::Unavailable,
            &mut renderer,
            &mut clipboard::Null,
            &mut Vec::new(),
        );
        renderer.reset(Rectangle::with_size(WINDOW));
        ui.draw(
            &mut renderer,
            &iced::Theme::Light,
            &renderer::Style {
                text_color: Color::BLACK,
            },
            mouse::Cursor::Unavailable,
        );
        cache = ui.into_cache();
        out = renderer
            .screenshot_frame(target, Color::WHITE)
            .expect("drawn for its target");
    }
    out
}

/// Across device scales, source transforms and source composite kernels,
/// compare the two immutable named read paths byte for byte. Both Readers
/// use the same unsnapped pane bounds and Bilinear snapshot sampling.
fn assert_every_scale_and_kernel(renderer: fn() -> Renderer) {
    let _runs = CompositionRuns::select(true);
    let mut failures = Vec::new();
    let mut cases = 0;
    for scale in [1.0, 1.25, 2.0] {
        for place in [
            Place::Moved(0.3),
            Place::Scaled(1.3),
            Place::Scaled(0.8),
            Place::Turned(17.0),
        ] {
            for quality in [
                FilterQuality::Bilinear,
                FilterQuality::CatmullRom,
                FilterQuality::Snap,
            ] {
                for (name, radius, chain) in chains() {
                    let source = TextureCache::new();
                    let want = shot_at(
                        renderer,
                        || {
                            stack![
                                source_placed(&source, place, quality),
                                container(
                                    frosted(source.clone())
                                        .radius(radius)
                                        .filter(chain.clone())
                                        .width(PANE.1)
                                        .height(PANE.1)
                                )
                                .padding(PANE.0)
                            ]
                            .into()
                        },
                        scale,
                    );
                    let source = TextureCache::new();
                    let got = shot_at(
                        renderer,
                        || {
                            let mut list = vec![Filter::Blur(Length::px(radius))];
                            list.extend(chain.filters().iter().copied());
                            stack![
                                source_placed(&source, place, quality),
                                container(
                                    layer(
                                        shape()
                                            .width(PANE.1)
                                            .height(PANE.1)
                                            .fill(Color::TRANSPARENT)
                                    )
                                    .pixel_snap(PixelSnap::Never)
                                    .filter_quality(FilterQuality::Bilinear)
                                    .backdrop_filter(FilterList::new(list))
                                    .backdrop(Backdrop::of(source.clone()))
                                )
                                .padding(PANE.0)
                            ]
                            .into()
                        },
                        scale,
                    );
                    cases += 1;
                    let (worst, count) = (
                        pixel_diff_all(&got, &want),
                        got.chunks(4)
                            .zip(want.chunks(4))
                            .filter(|(a, b)| a != b)
                            .count(),
                    );
                    println!(
                        "D56 {name} at scale {scale}, {place:?}, {quality:?}: glass vs grid worst \
                         {worst}, {count} px"
                    );
                    if worst != 0 {
                        failures.push(format!(
                            "{name} at scale {scale}, {place:?}, {quality:?}: {count} px differ, \
                             worst {worst}"
                        ));
                    }
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {cases} cases differ:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

fn pixel_diff_all(a: &[u8], b: &[u8]) -> u8 {
    a.iter()
        .zip(b)
        .map(|(x, y)| x.abs_diff(*y))
        .max()
        .unwrap_or(0)
}

#[test]
fn glass_agrees_with_the_grid_at_every_scale_and_kernel() {
    assert_every_scale_and_kernel(headless_tiny_skia);
}

#[test]
fn cells_draw_the_spill_as_one_texture_does() {
    assert_cells_draw_the_spill_as_one_texture_does(headless_tiny_skia);
}

#[test]
fn an_oversized_derivative_is_read_in_cells() {
    assert_an_oversized_derivative_is_read_in_cells(headless_tiny_skia, true);
}

#[cfg(feature = "wgpu")]
mod gpu {
    use super::*;

    /// Tests here whose GPU renderer uses more than the default video memory.
    const GPU_MIB: &[(&str, u64)] = &[];

    fn headless_wgpu() -> Renderer {
        iced_texture_cache::testing::gpu_permit::weighted(GPU_MIB, 160, || {
            iced_test::futures::futures::executor::block_on(<Renderer as Headless>::new(
                iced::Font::DEFAULT,
                iced::Pixels(16.0),
                Some("wgpu"),
            ))
        })
        .expect("a GPU adapter is available")
    }

    use iced::advanced::renderer::Headless;

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn gpu_glass_agrees_with_the_grid() {
        assert_glass_agrees_with_the_grid(headless_wgpu, &WHOLE);
    }

    /// D56: green since canonical glass (it was RED: D84, D91).
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn gpu_glass_off_the_lattice_agrees_with_the_grid() {
        assert_glass_agrees_with_the_grid(headless_wgpu, &FRACTIONAL);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn gpu_glass_in_a_group_agrees_with_the_grid() {
        assert_glass_in_a_group_agrees_with_the_grid(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn gpu_glass_in_a_group_follows_and_settles() {
        assert_glass_in_a_group_follows_and_settles(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn gpu_glass_in_a_group_agrees_at_every_scale() {
        let intel_arl = iced_texture_cache::testing::GpuFilters::new()
            .expect("a GPU adapter")
            .adapter()
            == "Intel(R) Graphics (ARL) (Vulkan)";
        let rounding_pixels: &[(usize, usize)] = if intel_arl {
            &[(75, 74), (73, 75), (74, 75)]
        } else {
            &[]
        };
        assert_glass_in_a_group_agrees_at_every_scale(headless_wgpu, rounding_pixels);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn gpu_cells_take_the_canonical_order() {
        assert_cells_take_the_canonical_order(headless_wgpu, true);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn gpu_glass_agrees_with_the_grid_at_every_scale_and_kernel() {
        assert_every_scale_and_kernel(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn gpu_cells_draw_the_spill_as_one_texture_does() {
        assert_cells_draw_the_spill_as_one_texture_does(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn gpu_an_oversized_derivative_is_read_in_cells() {
        assert_an_oversized_derivative_is_read_in_cells(headless_wgpu, true);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn gpu_an_oversized_texture_is_read_in_cells() {
        assert_an_oversized_texture_is_read_in_cells(headless_wgpu, true);
    }
}

type GroupDifference = (usize, usize, [u8; 4], [u8; 4]);

fn first_group_difference(glass: &[u8], grid: &[u8]) -> Option<GroupDifference> {
    glass
        .chunks(4)
        .zip(grid.chunks(4))
        .enumerate()
        .find(|(index, (a, b))| {
            let (x, y) = (index % WINDOW.width as usize, index / WINDOW.width as usize);
            let near = |v: usize| {
                v < WRAP_CORNER as usize || v >= WINDOW.width as usize - WRAP_CORNER as usize
            };
            !(near(x) && near(y)) && a != b
        })
        .map(|(index, (a, b))| {
            (
                index % WINDOW.width as usize,
                index / WINDOW.width as usize,
                <[u8; 4]>::try_from(a).unwrap(),
                <[u8; 4]>::try_from(b).unwrap(),
            )
        })
}
