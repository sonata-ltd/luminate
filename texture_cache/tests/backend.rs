//! End-to-end tests of the render backend through the public API:
//! record → composite → screenshot, with pixel assertions.
//!
//! The `tiny_skia` tests need no GPU. The wgpu tests are `#[ignore]`d: run them
//! locally on a machine with an adapter with
//! `cargo test -p iced_texture_cache, --include-ignored`; the CI `gpu` job
//! runs them on lavapipe.

#[path = "space/mod.rs"]
mod blending;

use iced_core::Renderer as _;
use iced_core::renderer::{Headless, Quad};
use iced_core::{Color, Point, Rectangle, Size, Vector};
use iced_texture_cache::transform::{Affine, Transform};
use iced_texture_cache::{
    Backend, Composite, FilterQuality, Frost, Record, Renderer, TextureCache, TextureRenderer,
};

const CANVAS: Size<u32> = Size {
    width: 8,
    height: 8,
};
const TEXTURE: Size<u32> = Size {
    width: 4,
    height: 4,
};

/// Select a compatibility path for its own oracle and restore the caller's mode.
struct CompositionRuns(bool);

impl CompositionRuns {
    fn select(enabled: bool) -> Self {
        let previous = iced_texture_cache::testing::composition_runs_enabled();
        iced_texture_cache::testing::composition_runs(enabled);
        Self(previous)
    }
}

impl Drop for CompositionRuns {
    fn drop(&mut self) {
        iced_texture_cache::testing::composition_runs(self.0);
    }
}

fn canvas() -> Rectangle {
    Rectangle::with_size(Size::new(8.0, 8.0))
}

/// RGBA of the pixel at `(x, y)` of an 8 x 8 screenshot.
fn pixel(rgba: &[u8], x: u32, y: u32) -> [u8; 4] {
    let i = ((y * CANVAS.width + x) * 4) as usize;
    [rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3]]
}

/// Records a solid red 4 x 4 px texture into `cache` at `scale_factor`.
fn record_red(renderer: &mut Renderer, cache: &TextureCache, scale_factor: f32) -> Record {
    renderer.record(cache, TEXTURE, scale_factor, |r| {
        let logical = 4.0 / scale_factor;
        r.fill_quad(
            Quad {
                bounds: Rectangle::with_size(Size::new(logical, logical)),
                ..Quad::default()
            },
            Color::from_rgb(1.0, 0.0, 0.0),
        );
    })
}

/// Composites `cache` at (2, 2) over white and returns the screenshot.
fn composite(renderer: &mut Renderer, cache: &TextureCache, opacity: f32) -> Vec<u8> {
    composite_with(renderer, cache, opacity, FilterQuality::Bilinear, 0.0)
}

/// Composites `cache` at (2, 2) shifted by `offset` on both axes, through
/// `filter`, over white.
fn composite_with(
    renderer: &mut Renderer,
    cache: &TextureCache,
    opacity: f32,
    filter: FilterQuality,
    offset: f32,
) -> Vec<u8> {
    renderer.reset(canvas());
    let bounds = Rectangle::new(Point::new(2.0 + offset, 2.0 + offset), Size::new(4.0, 4.0));
    renderer.draw_cached(
        cache,
        bounds,
        bounds,
        canvas(),
        Composite::new(filter).opacity(opacity),
    );
    renderer.screenshot(CANVAS, 1.0, Color::WHITE)
}

const WHITE: [u8; 4] = [255, 255, 255, 255];

/// D57's precision contract, point 2: an identity composite — opacity 1,
/// coverage 1, a whole-texel copy at unit scale onto a transparent target —
/// stores its source's bytes unchanged. A 16 × 16 source of 256 colours and
/// alphas (translucent mostly), copied into another texture: byte for byte.
fn assert_an_identity_composite_never_rounds(renderer: &mut Renderer) {
    use iced_texture_cache::testing::texture_bytes;
    let side = Size::new(16, 16);
    let quad = Rectangle::with_size(Size::new(16.0, 16.0));
    let source = TextureCache::new();
    let _ = renderer.record(&source, side, 1.0, |r| {
        for y in 0..16_u8 {
            for x in 0..16_u8 {
                r.fill_quad(
                    Quad {
                        bounds: Rectangle::new(
                            Point::new(f32::from(x), f32::from(y)),
                            Size::new(1.0, 1.0),
                        ),
                        ..Quad::default()
                    },
                    Color::from_rgba8(
                        x * 17,
                        255 - y * 17,
                        x.wrapping_mul(y).wrapping_mul(7),
                        f32::from(y * 16 + x) / 255.0,
                    ),
                );
            }
        }
    });
    let copy = TextureCache::new();
    let _ = renderer.record(&copy, side, 1.0, |r| {
        r.draw_cached(
            &source,
            quad,
            quad,
            quad,
            Composite::new(FilterQuality::Bilinear),
        );
    });
    let (size, want) = texture_bytes(renderer, source.id()).expect("the source is recorded");
    let (copied_size, got) = texture_bytes(renderer, copy.id()).expect("the copy is recorded");
    assert_eq!((size, copied_size), (side, side));
    let translucent = want
        .chunks(4)
        .filter(|texel| texel[3] > 0 && texel[3] < 255)
        .count();
    assert!(
        translucent >= 200,
        "the source has {translucent} translucent texels"
    );
    let differing: Vec<_> = want
        .chunks(4)
        .zip(got.chunks(4))
        .enumerate()
        .filter(|(_, (a, b))| a != b)
        .map(|(index, (a, b))| (index, a.to_vec(), b.to_vec()))
        .collect();
    assert!(
        differing.is_empty(),
        "an identity composite changed {} texels; first {:?}",
        differing.len(),
        differing.first()
    );
}

/// Composites `cache` at (2, 2) over white, cut to a radius far larger than
/// its 4 x 4 px: the corners have to be clamped to a circle, on every
/// backend alike.
fn composite_pill(renderer: &mut Renderer, cache: &TextureCache) -> Vec<u8> {
    renderer.reset(canvas());
    let bounds = Rectangle::new(Point::new(2.0, 2.0), Size::new(4.0, 4.0));
    renderer.draw_cached(
        cache,
        bounds,
        bounds,
        canvas(),
        Composite::new(FilterQuality::Bilinear).corners(iced::border::Radius::from(1000.0)),
    );
    renderer.screenshot(CANVAS, 1.0, Color::WHITE)
}

/// A radius too large for the rectangle rounds it into a circle rather than
/// cutting it away: the middle stays, the corner pixel goes.
fn assert_clamped_to_a_circle(shot: &[u8]) {
    assert_red(pixel(shot, 3, 3));
    assert_red(pixel(shot, 4, 4));
    let corner = pixel(shot, 2, 2);
    assert!(corner[1] > 60, "the corner is cut off: {corner:?}");
}

fn assert_red(px: [u8; 4]) {
    assert!(
        px[0] >= 250 && px[1] <= 3 && px[2] <= 3 && px[3] == 255,
        "pure red: {px:?}"
    );
}

/// The 80 x 80 canvas the corner and glass tests draw on: room for a pane
/// to overhang its source, or to sit where only a translated source is.
const WIDE: Size<u32> = Size {
    width: 80,
    height: 80,
};

fn wide() -> Rectangle {
    Rectangle::with_size(Size::new(80.0, 80.0))
}

/// RGBA of the pixel at `(x, y)` of an 80 x 80 screenshot.
fn wide_pixel(rgba: &[u8], x: u32, y: u32) -> [u8; 4] {
    let i = ((y * WIDE.width + x) * 4) as usize;
    [rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3]]
}

/// Records `cache` as a solid red square of `side` px, `inset` px inside a
/// texture `2 * inset` px larger: `inset` is the padding a `Cached` records
/// around its content.
fn record_padded_red(renderer: &mut Renderer, cache: &TextureCache, side: f32, inset: f32) {
    let texture = (side + 2.0 * inset) as u32;
    let _ = renderer.record(cache, Size::new(texture, texture), 1.0, |r| {
        r.fill_quad(
            Quad {
                bounds: Rectangle::new(Point::new(inset, inset), Size::new(side, side)),
                ..Quad::default()
            },
            Color::from_rgb(1.0, 0.0, 0.0),
        );
    });
}

fn plain() -> Composite {
    Composite::new(FilterQuality::Bilinear)
}

fn glass(corners: f32) -> Frost {
    Frost {
        radius: 2.0,
        corners: corners.into(),
        filter: iced_animate::filter::FilterList::none(),
    }
}

/// A 40 px red square with the standard 2 px of padding, composited at
/// (10, 10) with a 4 px radius. The padding is margin for the filter, not
/// content: the corner has to be cut on the content, so the content's own
/// corner pixel goes and its edge stays.
fn assert_corner_cut_on_the_content(renderer: &mut Renderer) {
    let cache = TextureCache::new();
    record_padded_red(renderer, &cache, 40.0, 2.0);
    renderer.reset(wide());
    renderer.draw_cached(
        &cache,
        Rectangle::new(Point::new(8.0, 8.0), Size::new(44.0, 44.0)),
        Rectangle::new(Point::new(10.0, 10.0), Size::new(40.0, 40.0)),
        wide(),
        plain().corners(4.0),
    );
    let shot = renderer.screenshot(WIDE, 1.0, Color::WHITE);

    let corner = wide_pixel(&shot, 10, 10);
    assert!(
        corner[1] >= 250,
        "the content's corner is cut away: {corner:?}"
    );
    assert_red(wide_pixel(&shot, 30, 10));
    assert_red(wide_pixel(&shot, 10, 30));
}

/// One pane of glass over a 40 px source, then a larger one overhanging it
/// on every side. The first rounds the source's corner; the second rounds
/// its own, well outside the source, so the source's corner must show.
fn assert_an_overhanging_pane_is_recut(renderer: &mut Renderer) {
    let cache = TextureCache::new();
    record_padded_red(renderer, &cache, 40.0, 0.0);
    let source = Rectangle::with_size(Size::new(40.0, 40.0));
    renderer.reset(wide());
    renderer.draw_cached(&cache, source, source, wide(), plain());

    renderer.reset(wide());
    renderer.draw_frosted(
        &cache,
        source,
        wide(),
        Transform::IDENTITY,
        1.0,
        glass(12.0),
    );
    let _ = renderer.screenshot(WIDE, 1.0, Color::WHITE);

    renderer.reset(wide());
    renderer.draw_frosted(
        &cache,
        Rectangle::new(Point::new(-20.0, -20.0), Size::new(80.0, 80.0)),
        wide(),
        Transform::IDENTITY,
        1.0,
        glass(12.0),
    );
    let shot = renderer.screenshot(WIDE, 1.0, Color::WHITE);
    // What the overhanging pane alone draws: its corners are far outside
    // the source, so none cuts the source's corner. (The blur reads
    // transparency past the source — edgeMode none — so the corner is not
    // pure red; it is what a fresh draw of this pane gives.)
    let cache = TextureCache::new();
    record_padded_red(renderer, &cache, 40.0, 0.0);
    renderer.reset(wide());
    renderer.draw_cached(&cache, source, source, wide(), plain());
    renderer.reset(wide());
    renderer.draw_frosted(
        &cache,
        Rectangle::new(Point::new(-20.0, -20.0), Size::new(80.0, 80.0)),
        wide(),
        Transform::IDENTITY,
        1.0,
        glass(12.0),
    );
    let fresh = renderer.screenshot(WIDE, 1.0, Color::WHITE);
    assert_eq!(wide_pixel(&shot, 1, 1), wide_pixel(&fresh, 1, 1));
    // And the pane draws there: red, not the white past a cut corner — red
    // over white at more than 0.37 of its alpha, read back in the backend's
    // blending space (D62; takeover 35: was `green < 160`, that alpha in
    // encoded bytes only).
    let corner = wide_pixel(&shot, 1, 1);
    let alpha = red_alpha(blending::Space::of(renderer), corner[1]);
    assert!(
        corner[0] >= 250 && alpha > 1.0 - 160.0 / 255.0,
        "drawn: {corner:?} (red at {alpha:.3})"
    );
}

/// The alpha red was drawn at over white, from the green it left (`1 − a`
/// of white, in `space`).
fn red_alpha(space: blending::Space, green: u8) -> f64 {
    1.0 - space.of_encoded(f64::from(green) / 255.0)
}

/// A source composited inside an ancestor's translation lands 30 px to the
/// right of its bounds; a pane of glass there has to find it there.
fn assert_glass_finds_a_translated_source(renderer: &mut Renderer) {
    let cache = TextureCache::new();
    record_padded_red(renderer, &cache, 40.0, 0.0);
    let source = Rectangle::with_size(Size::new(40.0, 40.0));
    renderer.reset(wide());
    renderer.with_translation(Vector::new(30.0, 0.0), |r| {
        r.draw_cached(&cache, source, source, wide(), plain());
    });

    // Only the glass is drawn, so only the backdrop can colour the pixel.
    renderer.reset(wide());
    renderer.draw_frosted(
        &cache,
        Rectangle::new(Point::new(45.0, 10.0), Size::new(10.0, 10.0)),
        wide(),
        Transform::IDENTITY,
        1.0,
        glass(0.0),
    );
    let shot = renderer.screenshot(WIDE, 1.0, Color::WHITE);
    assert_red(wide_pixel(&shot, 50, 15));
}

/// A pane inside the same translation as its source is drawn where that
/// translation puts it, not twice as far.
fn assert_translated_glass_is_drawn_once_translated(renderer: &mut Renderer) {
    let cache = TextureCache::new();
    record_padded_red(renderer, &cache, 40.0, 0.0);
    let source = Rectangle::with_size(Size::new(40.0, 40.0));
    renderer.reset(wide());
    renderer.with_translation(Vector::new(30.0, 0.0), |r| {
        r.draw_cached(&cache, source, source, wide(), plain());
    });

    renderer.reset(wide());
    renderer.with_translation(Vector::new(30.0, 0.0), |r| {
        r.draw_frosted(
            &cache,
            Rectangle::new(Point::new(10.0, 10.0), Size::new(10.0, 10.0)),
            wide(),
            Transform::IDENTITY,
            1.0,
            glass(0.0),
        );
    });
    let shot = renderer.screenshot(WIDE, 1.0, Color::WHITE);
    assert_red(wide_pixel(&shot, 45, 15));
    assert_eq!(wide_pixel(&shot, 75, 15), WHITE, "drawn twice as far");
}

/// Glass over a 40 px source drawn stretched to `side`, with the source
/// itself cleared so only the backdrop shows.
fn glass_over_a_source_drawn_at(
    renderer: &mut Renderer,
    cache: &TextureCache,
    side: f32,
) -> Vec<u8> {
    let bounds = Rectangle::with_size(Size::new(side, side));
    renderer.reset(wide());
    renderer.draw_cached(cache, bounds, bounds, wide(), plain());
    renderer.reset(wide());
    renderer.draw_frosted(cache, bounds, wide(), Transform::IDENTITY, 1.0, glass(12.0));
    renderer.screenshot(WIDE, 1.0, Color::WHITE)
}

/// Glass at 40 px, then at 80 px over the same source stretched to match.
/// Crop, radius and normalised shape are all unchanged, but the radius now
/// spans half as many of the source's texels: a warmed cache has to cut
/// the same corner a fresh one does.
fn assert_a_rescaled_pane_is_recut(mut warmed: Renderer, mut fresh: Renderer) {
    let cache = TextureCache::new();
    record_padded_red(&mut warmed, &cache, 40.0, 0.0);
    let _ = glass_over_a_source_drawn_at(&mut warmed, &cache, 40.0);
    let reused = glass_over_a_source_drawn_at(&mut warmed, &cache, 80.0);

    let cache = TextureCache::new();
    record_padded_red(&mut fresh, &cache, 40.0, 0.0);
    let expected = glass_over_a_source_drawn_at(&mut fresh, &cache, 80.0);

    assert_eq!(wide_pixel(&reused, 5, 5), wide_pixel(&expected, 5, 5));
}

/// A 40 px square with only its top-left corner rounded, at 40 px. The arc
/// runs the whole top edge, so a pixel past the midpoint is cut too.
fn assert_a_corner_is_cut_across_its_full_extent(renderer: &mut Renderer) {
    let cache = TextureCache::new();
    record_padded_red(renderer, &cache, 40.0, 0.0);
    let bounds = Rectangle::with_size(Size::new(40.0, 40.0));
    renderer.reset(wide());
    renderer.draw_cached(
        &cache,
        bounds,
        bounds,
        wide(),
        plain().corners(iced::border::Radius {
            top_left: 40.0,
            ..iced::border::Radius::default()
        }),
    );
    let shot = renderer.screenshot(WIDE, 1.0, Color::WHITE);

    // The arc is centred on (40, 40): (21.5, 0.5) is 43.6 px from it.
    assert_eq!(wide_pixel(&shot, 21, 0), WHITE, "cut past the midpoint");
    assert_red(wide_pixel(&shot, 30, 30));
}

/// A 40 px opaque red texture with no padding, composited at the fractional
/// position (20.7, 20.7): its edges cross pixel 20 on both axes, which it
/// covers by 0.3, and the backend has to draw that coverage there rather
/// than stop at the first pixel whose centre the quad contains.
fn composite_at_a_fractional_position(renderer: &mut Renderer) -> Vec<u8> {
    let cache = TextureCache::new();
    record_padded_red(renderer, &cache, 40.0, 0.0);
    renderer.reset(wide());
    let bounds = Rectangle::new(Point::new(20.7, 20.7), Size::new(40.0, 40.0));
    renderer.draw_cached(&cache, bounds, bounds, wide(), plain());
    renderer.screenshot(WIDE, 1.0, Color::WHITE)
}

/// The pixels the fractional edges cross are a mix of red into white: 30 %
/// on the near edges (green 179 blended in sRGB, as the software backend
/// does, and lighter blended in linear light, as wgpu does) and 70 % on the
/// far ones, which end at 60.7 (76, or about 150 in linear light). The pixels inside are solid and the ones
/// outside untouched.
fn assert_a_fractional_edge_keeps_its_coverage(shot: &[u8]) {
    let partly = |(x, y): (u32, u32), green: std::ops::RangeInclusive<u8>| {
        let px = wide_pixel(shot, x, y);
        assert!(
            px[0] >= 250 && green.contains(&px[1]) && px[1].abs_diff(px[2]) <= 2,
            "({x}, {y}) is partly covered: {px:?}"
        );
    };
    for at in [(20, 40), (40, 20)] {
        partly(at, 150..=235);
    }
    for at in [(60, 40), (40, 60)] {
        partly(at, 50..=165);
    }
    assert_red(wide_pixel(shot, 21, 40));
    assert_red(wide_pixel(shot, 40, 21));
    assert_eq!(wide_pixel(shot, 19, 40), WHITE);
    assert_eq!(wide_pixel(shot, 61, 40), WHITE);
}

/// [`composite_at_a_fractional_position`] against an independent reference
/// in the backend's own blending space (D62), every pixel: the red square's
/// box `[20.7, 60.7)²` covers each pixel by its exact area, and that much
/// red is drawn over the white page in that space, stored either way.
/// Takeover 35: replaces `a_fractional_edge_matches_the_software_backend`
/// (CPU vs GPU within 6; the spaces differ by 73 at a 30 % edge).
fn assert_a_fractional_edge_matches_the_reference(renderer: &mut Renderer) {
    let space = blending::Space::of(renderer);
    let shot = composite_at_a_fractional_position(renderer);
    let overlap = |p: u32| {
        let (lo, hi) = (f64::from(p).max(20.7), f64::from(p + 1).min(60.7));
        (hi - lo).max(0.0)
    };
    let mut bad = Vec::new();
    for y in 0..WIDE.height {
        for x in 0..WIDE.width {
            let cover = overlap(x) * overlap(y);
            let px = wide_pixel(&shot, x, y);
            for (c, red) in [255, 0, 0].into_iter().enumerate() {
                let want = space.over(red, cover, 255);
                if !blending::holds(px[c], want) {
                    bad.push(format!("({x}, {y}) c{c}: {} want {want:.2}", px[c]));
                }
            }
        }
    }
    assert!(
        bad.is_empty(),
        "{space:?}: {} values off the reference, first: {}",
        bad.len(),
        bad[..bad.len().min(6)].join("; ")
    );
}

/// Records `cache` as a 40 px square, red on the left and blue on the right.
fn record_halves(renderer: &mut Renderer, cache: &TextureCache) {
    let _ = renderer.record(cache, Size::new(40, 40), 1.0, |r| {
        r.fill_quad(
            Quad {
                bounds: Rectangle::new(Point::ORIGIN, Size::new(20.0, 40.0)),
                ..Quad::default()
            },
            Color::from_rgb(1.0, 0.0, 0.0),
        );
        r.fill_quad(
            Quad {
                bounds: Rectangle::new(Point::new(20.0, 0.0), Size::new(20.0, 40.0)),
                ..Quad::default()
            },
            Color::from_rgb(0.0, 0.0, 1.0),
        );
    });
}

/// Glass over a source turned by `degrees`, clockwise on screen, about its
/// centre, with only the glass drawn: only the backdrop colours the pixels.
fn glass_over_a_turned_source(renderer: &mut Renderer, degrees: f32, corners: f32) -> Vec<u8> {
    let cache = TextureCache::new();
    record_halves(renderer, &cache);
    let bounds = Rectangle::new(Point::new(20.0, 20.0), Size::new(40.0, 40.0));
    let turn = Affine::with_rotation(iced_core::Degrees(degrees)).around(bounds.center());
    renderer.reset(wide());
    renderer.draw_cached(&cache, bounds, bounds, wide(), plain().transform(turn));

    renderer.reset(wide());
    renderer.draw_frosted(
        &cache,
        bounds,
        wide(),
        Transform::IDENTITY,
        1.0,
        glass(corners),
    );
    renderer.screenshot(WIDE, 1.0, Color::WHITE)
}

/// A quarter turn: what was the source's left (red) is now its top, its
/// right (blue) its bottom, and the backdrop has to read it that way round.
fn assert_glass_follows_a_turned_source(renderer: &mut Renderer) {
    let shot = glass_over_a_turned_source(renderer, 90.0, 0.0);

    let red = |px: [u8; 4]| px[0] >= 200 && px[2] <= 55;
    let blue = |px: [u8; 4]| px[2] >= 200 && px[0] <= 55;
    for (x, y) in [(30, 26), (50, 26)] {
        let px = wide_pixel(&shot, x, y);
        assert!(red(px), "({x}, {y}) is on the turned top, red: {px:?}");
    }
    for (x, y) in [(30, 54), (50, 54)] {
        let px = wide_pixel(&shot, x, y);
        assert!(blue(px), "({x}, {y}) is on the turned bottom, blue: {px:?}");
    }
}

/// Glass turned with its source reads the source's own orientation back:
/// a pane under the same quarter turn, over the same footprint, shows red
/// on its left and blue on its right in its own frame, which is the top and
/// bottom on screen. Its rounded corners turn with it.
fn assert_turned_glass_reads_its_turned_source(renderer: &mut Renderer) {
    let cache = TextureCache::new();
    record_halves(renderer, &cache);
    let bounds = Rectangle::new(Point::new(20.0, 20.0), Size::new(40.0, 40.0));
    let quarter = Affine::with_rotation(iced_core::Degrees(90.0)).around(bounds.center());
    renderer.reset(wide());
    renderer.draw_cached(&cache, bounds, bounds, wide(), plain().transform(quarter));

    // A pane over the source's left half only, in the source's own frame.
    let left = Rectangle::new(Point::new(20.0, 20.0), Size::new(20.0, 40.0));
    renderer.reset(wide());
    renderer.draw_frosted(
        &cache,
        left,
        wide(),
        Transform::from(quarter),
        1.0,
        glass(0.0),
    );
    let shot = renderer.screenshot(WIDE, 1.0, Color::WHITE);

    // Turned, that half covers y = 20..40 across x = 20..60, and is red.
    let px = wide_pixel(&shot, 40, 30);
    assert!(
        px[0] >= 200 && px[2] <= 55,
        "the turned pane is red: {px:?}"
    );
    // The other half of the source is not under the pane.
    assert_eq!(wide_pixel(&shot, 40, 50), WHITE);
}

/// `glass_over_a_turned_source` against an independent reference, every
/// pixel, in the backend's own blending space (D62; takeover 37: replaces the
/// cross-backend `the_backends_agree_on_glass_over_a_turned_source`, within
/// 8, which the spaces broke by 73).
///
/// The reference is D56's canonical order (review round GLASS; the build
/// round's model blurred the source in its own texels and resampled the
/// result through the turn, the order D84 found wrong):
/// 1. the source (`space::resample::Composite`: bilinear, its quad's edges
///    ramping one device pixel wide) sampled into the window's device
///    lattice over transparent, each texel a store of it (wgpu: its sRGB
///    cache, the colour held at D85's cap for the stored alpha; tiny-skia:
///    the straight colour and alpha stored, then premultiplied);
/// 2. each texel loaded as the filter's working byte (D64's load, typed in
///    `space::glass::working`; tiny-skia's bytes as they are);
/// 3. the exact Gaussian of the pane's radius (σ 2 device pixels,
///    `filter_reference::axis_weights`), whose weights are positive, so
///    the least and most each blurred value can be are the blurs of the
///    least and most texels;
/// 4. each result a store of a value in that range (`Derivative::between`;
///    wgpu: carried into its sRGB cache by D64's store);
/// 5. read as a whole-texel copy, cut by the pane (its corners too), over
///    white.
#[allow(clippy::too_many_lines, clippy::cast_possible_wrap)] // the model's five steps; a 128-texel lattice
fn assert_glass_over_a_turned_source_matches_the_reference(renderer: &mut Renderer) {
    use blending::glass::{Derivative, Glass, working};
    use blending::resample::{
        Composite as Source, IDENTITY, Kernel, Texture, around, invert, rotate,
    };
    use blending::{Space, encode, linear_limit, stored};
    const SIGMA: f64 = 2.0;
    // The lattice the model spans: the window, and past it as far as the
    // blur reaches (the source lies inside the window: nothing past it).
    const LO: i64 = -24;
    const HI: i64 = 104;
    let _legacy = CompositionRuns::select(false);
    let side = (HI - LO) as usize;
    let space = Space::of(renderer);
    let mut halves = Texture::new(40, 40);
    halves.fill(0, 0, 20, 40, [255, 0, 0]);
    halves.fill(20, 0, 40, 40, [0, 0, 255]);
    let weights = filter_reference::axis_weights(SIGMA, 0.0);
    // Step 1 and 2 for one lattice texel: the least and most working byte
    // per channel, premultiplied encoded RGBA.
    let lattice_texel = |colour: [f64; 4], coverage: f64| -> ([f64; 4], [f64; 4]) {
        let mut lo = [f64::INFINITY; 4];
        let mut hi = [f64::NEG_INFINITY; 4];
        let mut note = |c: usize, v: u8| {
            lo[c] = lo[c].min(f64::from(v));
            hi[c] = hi[c].max(f64::from(v));
        };
        let (a0, a1) = stored(255.0 * colour[3] * coverage);
        for a in a0..=a1 {
            note(3, a);
            for c in 0..3 {
                match space {
                    Space::Linear => {
                        let (b0, b1) = stored(255.0 * encode(colour[c] * coverage));
                        for b in b0..=b1 {
                            note(c, working(b.min(linear_limit(a)), a));
                        }
                    }
                    Space::Encoded => {
                        if colour[3] <= 0.0 || a == 0 {
                            note(c, 0);
                            continue;
                        }
                        let (s0, s1) = stored((colour[c] / colour[3] * 255.0).min(255.0));
                        for s in s0..=s1 {
                            let (p0, p1) = stored(f64::from(s) * f64::from(a) / 255.0);
                            note(c, p0);
                            note(c, p1);
                        }
                    }
                }
            }
        }
        (lo, hi)
    };
    // Step 3, separably, on one bound's texels.
    let blur = |texels: &[[f64; 4]]| -> Vec<[f64; 4]> {
        let pass = |input: &[[f64; 4]], across: bool| {
            let mut out = vec![[0.0; 4]; side * side];
            for y in 0..side {
                for x in 0..side {
                    let mut sum = [0.0; 4];
                    for &(i, w) in &weights {
                        let (sx, sy) = if across {
                            (x as i64 + i, y as i64)
                        } else {
                            (x as i64, y as i64 + i)
                        };
                        if (0..side as i64).contains(&sx) && (0..side as i64).contains(&sy) {
                            let t = input[sy as usize * side + sx as usize];
                            for c in 0..4 {
                                sum[c] += w * t[c];
                            }
                        }
                    }
                    out[y * side + x] = sum;
                }
            }
            out
        };
        pass(&pass(texels, true), false)
    };
    let mut failures = Vec::new();
    for (degrees, corners) in [(90.0, 0.0), (30.0, 0.0), (30.0, 10.0), (0.0, 10.0)] {
        let source = Source {
            to_local: invert(around(rotate(degrees), 40.0, 40.0)),
            bounds: [20.0, 20.0, 40.0, 40.0],
            texture: halves.clone(),
            kernel: Kernel::Bilinear,
            corners: None,
        };
        let (mut lo, mut hi) = (vec![[0.0; 4]; side * side], vec![[0.0; 4]; side * side]);
        for py in 0..WIDE.height {
            for px in 0..WIDE.width {
                if let Some((colour, coverage)) = source.at(space, px, py) {
                    let at = (i64::from(py) - LO) as usize * side + (i64::from(px) - LO) as usize;
                    (lo[at], hi[at]) = lattice_texel(colour, coverage);
                }
            }
        }
        let (lo, hi) = (blur(&lo), blur(&hi));
        let derivative = Derivative::between([LO, LO, HI, HI], |x, y| {
            let at = (y - LO) as usize * side + (x - LO) as usize;
            (lo[at], hi[at])
        });
        let glass = Glass {
            derivative,
            to_source: IDENTITY,
            pane: [20.0, 20.0, 40.0, 40.0],
            radii: [corners; 4],
        };
        #[allow(clippy::cast_possible_truncation)] // whole degrees and radii
        let shot = glass_over_a_turned_source(renderer, degrees as f32, corners as f32);
        let (bad, first) = glass.check(&shot, WIDE.width, space, 6);
        if bad > 0 {
            failures.push(format!(
                "{degrees} degrees, radius {corners}: {bad} px, {}",
                first.join("; ")
            ));
        }
    }
    assert!(failures.is_empty(), "{space:?}: {}", failures.join(" | "));
}

/// D56's canonical derivative is let go once its glass is no longer drawn
/// (assumption G6, review round GLASS): glass over a turned source reads one
/// (it is off the device lattice), and a few frames drawing no glass at
/// all free it. They were aged only when canonical glass was drawn again.
fn assert_a_canonical_derivative_goes_with_its_glass(renderer: &mut Renderer) {
    use iced_texture_cache::testing::canonical_glass_held;
    let _legacy = CompositionRuns::select(false);
    let before = canonical_glass_held();
    let _ = glass_over_a_turned_source(renderer, 30.0, 0.0);
    assert_eq!(
        canonical_glass_held(),
        before + 1,
        "glass over a turned source reads a canonical derivative"
    );
    for _ in 0..4 {
        renderer.reset(wide());
        let _ = renderer.screenshot(WIDE, 1.0, Color::WHITE);
    }
    assert_eq!(
        canonical_glass_held(),
        before,
        "the derivative of glass no longer drawn is let go"
    );
}

/// Two still panes of glass over one turned source share its canonical
/// derivative; on the software backend each pane's resample of it is kept,
/// so frames at rest resample nothing (GATE's GL-R3: one resample was kept
/// per derivative, so two panes replaced each other's every frame).
#[cfg(feature = "tiny-skia")]
fn assert_still_panes_over_one_source_resample_once(renderer: &mut Renderer) {
    use iced_texture_cache::testing::resample_count;
    let _legacy = CompositionRuns::select(false);
    let cache = TextureCache::new();
    record_halves(renderer, &cache);
    let bounds = Rectangle::new(Point::new(20.0, 20.0), Size::new(40.0, 40.0));
    let turn = Affine::with_rotation(iced_core::Degrees(30.0)).around(bounds.center());
    renderer.reset(wide());
    renderer.draw_cached(&cache, bounds, bounds, wide(), plain().transform(turn));
    let _ = renderer.screenshot(WIDE, 1.0, Color::WHITE);
    let mut per_frame = Vec::new();
    for _ in 0..5 {
        let before = resample_count(renderer);
        renderer.reset(wide());
        for pane in [
            Rectangle::new(Point::new(20.0, 20.0), Size::new(20.0, 40.0)),
            Rectangle::new(Point::new(40.0, 20.0), Size::new(20.0, 40.0)),
        ] {
            renderer.draw_frosted(&cache, pane, wide(), Transform::IDENTITY, 1.0, glass(0.0));
        }
        let _ = renderer.screenshot(WIDE, 1.0, Color::WHITE);
        per_frame.push(resample_count(renderer) - before);
    }
    println!("resamples per frame, two still panes: {per_frame:?}");
    // The first frame also samples the source into the lattice (a
    // composite, counted too).
    assert!(per_frame[0] >= 2, "each pane resamples: {per_frame:?}");
    assert!(
        per_frame[1..].iter().all(|n| *n == 0),
        "still panes resample again: {per_frame:?}"
    );
}

/// A 4 × 40 rectangle stretched ten times across, `scale(10, 1)` about its
/// top-left corner at (20, 20): 40 device pixels square. Its left and right
/// edges must still ramp across one *device* pixel, not one local unit,
/// which is ten of them.
fn stretched() -> (Rectangle, Affine) {
    let bounds = Rectangle::new(Point::new(20.0, 20.0), Size::new(4.0, 40.0));
    let map = Affine::with_scale(10.0, 1.0).around(bounds.position());
    (bounds, map)
}

/// Every pixel at least one device pixel inside the stretched shape is
/// solid red, and the ramp is one pixel wide: the pixel straddling the
/// edge is partly covered, the one outside is untouched. Along the left and
/// right edges at mid-height, away from any corner.
fn assert_a_stretched_mask_ramps_across_one_device_pixel(shot: &[u8], space: blending::Space) {
    for x in [21, 22, 25, 54, 58, 59] {
        assert_red(wide_pixel(shot, x, 40));
    }
    // The edges are at x = 20.5 and 60.5: pixels 20 and 60 straddle them,
    // partly covered: red over white at between 30/255 and 225/255 of
    // white's green left, as an alpha in the backend's blending space (D62;
    // takeover 35: was `30 < green < 225`, those alphas in encoded bytes).
    for x in [20, 60] {
        let px = wide_pixel(shot, x, 40);
        let alpha = red_alpha(space, px[1]);
        assert!(
            px[0] >= 250 && alpha > 1.0 - 225.0 / 255.0 && alpha < 1.0 - 30.0 / 255.0,
            "({x}, 40) ramps: {px:?} (red at {alpha:.3})"
        );
    }
    for x in [18, 61] {
        assert_eq!(wide_pixel(shot, x, 40), WHITE, "({x}, 40) is outside");
    }
}

/// A rounded composite stretched by `stretched`: its corner mask, which cuts
/// the straight edges too, must ramp across one device pixel in every
/// direction.
fn stretched_rounded_composite(renderer: &mut Renderer) -> Vec<u8> {
    let cache = TextureCache::new();
    let _ = renderer.record(&cache, Size::new(4, 40), 1.0, |r| {
        r.fill_quad(
            Quad {
                bounds: Rectangle::with_size(Size::new(4.0, 40.0)),
                ..Quad::default()
            },
            Color::from_rgb(1.0, 0.0, 0.0),
        );
    });
    let (bounds, map) = stretched();
    // The edges sit half a device pixel off the grid, so the ramp shows.
    let map = Affine::with_translation(Vector::new(0.5, 0.0)) * map;
    renderer.reset(wide());
    renderer.draw_cached(
        &cache,
        bounds,
        bounds,
        wide(),
        plain().corners(1.0).transform(map),
    );
    renderer.screenshot(WIDE, 1.0, Color::WHITE)
}

/// A square pane of glass, stretched by `stretched`, over an opaque red
/// source larger than it: only the pane's own edges cut the backdrop.
fn stretched_glass(renderer: &mut Renderer) -> Vec<u8> {
    let cache = TextureCache::new();
    record_padded_red(renderer, &cache, 80.0, 0.0);
    let source = wide();
    renderer.reset(wide());
    renderer.draw_cached(&cache, source, source, wide(), plain());

    let (bounds, map) = stretched();
    let map = Affine::with_translation(Vector::new(0.5, 0.0)) * map;
    renderer.reset(wide());
    renderer.draw_frosted(
        &cache,
        bounds,
        wide(),
        Transform::from(map),
        1.0,
        glass(0.0),
    );
    renderer.screenshot(WIDE, 1.0, Color::WHITE)
}

/// `stretched`'s map with the half-pixel nudge both draws add: local units
/// to device pixels.
fn stretched_map() -> blending::resample::H {
    use blending::resample::{around, scale, then, translate};
    then(translate(0.5, 0.0), around(scale(10.0, 1.0), 20.0, 20.0))
}

/// Both stretched draws against an independent reference, every pixel, in
/// the backend's own blending space (D62; takeover 36: replaces the
/// cross-backend `the_backends_agree_on_stretched_masks`, within 8, which
/// the spaces broke by 73, and makes takeover 35's alpha BOUND exact). The
/// composite: its 4 × 40 opaque red texture read bilinearly (red wherever
/// it is read), times its quad's edge ramp and its 1-unit rounded mask,
/// both one device pixel wide through the stretch. The glass: the blurred
/// red source, uniform red under the whole pane (the source covers the
/// window, the pane lies 20 px inside its edges, past the blur's reach),
/// times the pane's own coverage. Each over white, stored as the backend
/// stores it (`space::resample`).
fn assert_stretched_masks_match_the_reference(renderer: &mut Renderer) {
    use blending::resample::{apply, check, invert, jacobian};
    // The composition runs' contract (D77/D93), which the composite's
    // reference below models.
    let _runs = CompositionRuns::select(true);
    let space = blending::Space::of(renderer);
    let shape = [20.0, 20.0, 4.0, 40.0];
    let to_local = invert(stretched_map());
    let red = [1.0, 0.0, 0.0, 1.0];
    let pane = |x: u32, y: u32| {
        let centre = (f64::from(x) + 0.5, f64::from(y) + 0.5);
        let (lx, ly, _) = apply(to_local, centre);
        let k = blending::resample::rounded_coverage(
            (lx - shape[0], ly - shape[1]),
            (shape[2], shape[3]),
            [0.0; 4],
            jacobian(to_local, centre),
        );
        (k > 0.0).then_some((red, k))
    };
    let shot = stretched_rounded_composite(renderer);
    let (bad, first) = check_exact_stretched(&shot, space);
    assert_eq!(bad, 0, "{space:?} composite: {}", first.join("; "));
    let _legacy = CompositionRuns::select(false);
    let shot = stretched_glass(renderer);
    let (bad, first) = check(&shot, WIDE.width, space, pane, 8);
    assert_eq!(bad, 0, "{space:?} glass: {}", first.join("; "));
}

/// The stretched rounded composite against the independent EXACT reference
/// (`coverage_reference`; finish pass RUNSON, D77/D93: composition runs
/// store a pixel's exact covered area, quantised once — the earlier model
/// was the composite path's centre ramps, 243 vs 240–241 at (20, 20) on
/// wgpu, where the exact area is 0.1046 and the ramp 0.1206). The red
/// opaque texture shades red wherever the plane covers (D83/D96), so the
/// pixel is one element, sample red, over the target:
/// Both backends fold over the actual white destination at the run boundary
/// and store once, in their own blending space. No transparent intermediate
/// is introduced before that store.
fn check_exact_stretched(shot: &[u8], space: blending::Space) -> (usize, Vec<String>) {
    use coverage_reference::{Decision, Element, Op, Plane, Run, pixel};
    // `stretched_map` as a column-major matrix: x' = 10·x − 179.5, y' = y.
    let mut matrix = [0.0_f32; 16];
    matrix[0] = 10.0;
    matrix[5] = 1.0;
    matrix[10] = 1.0;
    matrix[15] = 1.0;
    matrix[12] = -179.5;
    let mut plane = Plane::new(matrix, [20.0, 20.0, 4.0, 40.0]);
    plane.radii = [[1.0, 1.0]; 4];
    let reference_space = match space {
        blending::Space::Linear => coverage_reference::Space::Linear,
        blending::Space::Encoded => coverage_reference::Space::Encoded,
    };
    let run = Run {
        scale: 1.0,
        elements: vec![Element {
            plane,
            sample: [1.0, 0.0, 0.0, 1.0],
            op: Op::Over,
        }],
        destination: [1.0; 4],
    };
    let (mut bad, mut first) = (0, Vec::new());
    for y in 0..WIDE.height {
        for x in 0..WIDE.width {
            let (px, py) = (x.cast_signed(), y.cast_signed());
            let byte = match pixel(&run, reference_space, px, py, 48) {
                Ok(Decision::Byte(byte)) => byte,
                other => panic!("the reference decides ({x}, {y}): {other:?}"),
            };
            let want: [(u8, u8); 3] = std::array::from_fn(|c| (byte[c], byte[c]));
            let got = wide_pixel(shot, x, y);
            if (0..3).any(|c| !(want[c].0..=want[c].1).contains(&got[c])) {
                bad += 1;
                if first.len() < 8 {
                    first.push(format!("({x}, {y}) {got:?} want {want:?} (run {byte:?})"));
                }
            }
        }
    }
    (bad, first)
}

/// Two panes of glass over an opaque red source that land on the same
/// screen rectangle, (20, 20.4) by 40 × 40: one laid out that size, one
/// laid out 4 × 40 and stretched ten times across. Their pictures must be
/// the same pixel for pixel, corners included: which edge a pixel is
/// nearest is a question about the screen, not about the layout.
fn equivalent_panes(renderer: &mut Renderer) -> (Vec<u8>, Vec<u8>) {
    let cache = TextureCache::new();
    record_padded_red(renderer, &cache, 80.0, 0.0);
    renderer.reset(wide());
    renderer.draw_cached(&cache, wide(), wide(), wide(), plain());

    let mut pane = |bounds: Rectangle, transform: Transform| {
        renderer.reset(wide());
        renderer.draw_frosted(&cache, bounds, wide(), transform, 1.0, glass(0.0));
        renderer.screenshot(WIDE, 1.0, Color::WHITE)
    };
    let origin = Point::new(20.0, 20.4);
    let square = pane(
        Rectangle::new(origin, Size::new(40.0, 40.0)),
        Transform::IDENTITY,
    );
    let stretched = pane(
        Rectangle::new(origin, Size::new(4.0, 40.0)),
        Transform::from(Affine::with_scale(10.0, 1.0).around(origin)),
    );
    (square, stretched)
}

fn assert_equivalent_panes_agree(renderer: &mut Renderer) {
    let (square, stretched) = equivalent_panes(renderer);
    // The corner pixel the reviewer measured, then every pixel.
    assert_eq!(
        wide_pixel(&stretched, 20, 20),
        wide_pixel(&square, 20, 20),
        "the top-left corner pixel"
    );
    let worst = square
        .iter()
        .zip(&stretched)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    assert!(worst <= 2, "the panes differ by {worst}");
}

/// Composites and panes of glass under maps with finite coefficients that
/// overflow `f32` on the way to the screen, at zero size, and through a
/// non-finite clip. Nothing may panic, and nothing non-finite may reach the
/// backend: each draws what `f32` can place, or nothing. Far off screen,
/// nothing shows.
fn assert_extreme_maps_draw_safely(renderer: &mut Renderer) {
    let cache = TextureCache::new();
    record_padded_red(renderer, &cache, 40.0, 0.0);
    let bounds = Rectangle::new(Point::new(20.0, 20.0), Size::new(40.0, 40.0));
    let maps = [
        Affine::with_scale(1e20, 2e20),
        Affine::with_scale(1e20, 1e-20),
        Affine::with_scale(1.01e-4, 1.01e-4),
        Affine::new(1.0, 0.0, 1e20, 1.0, 0.0, 0.0),
        Affine::new(1e20, 1.5e20, 1e20, 1e20, 0.0, 0.0),
        Affine::new(3e38, 0.0, 0.0, 3e38, 0.0, 0.0),
        Affine::with_translation(Vector::new(1e30, -1e30)),
        Affine::with_translation(Vector::new(3e38, 3e38)),
    ];
    for map in maps {
        for around in [bounds.position(), bounds.center()] {
            let map = map.around(around);
            renderer.reset(wide());
            renderer.draw_cached(
                &cache,
                bounds,
                bounds,
                wide(),
                plain().corners(4.0).transform(map),
            );
            renderer.draw_frosted(
                &cache,
                bounds,
                wide(),
                Transform::from(map),
                1.0,
                glass(4.0),
            );
            let shot = renderer.screenshot(WIDE, 1.0, Color::WHITE);
            if map.translation().x.abs() >= 1e30 {
                assert!(
                    shot.chunks(4).all(|px| px == WHITE),
                    "{map:?} is far off screen"
                );
            }
        }
    }

    // Zero size: a projection would divide by it.
    let empty = Rectangle::new(Point::new(20.0, 20.0), Size::new(0.0, 40.0));
    renderer.reset(wide());
    renderer.draw_cached(&cache, empty, empty, wide(), plain());
    renderer.draw_frosted(&cache, empty, wide(), Transform::IDENTITY, 1.0, glass(4.0));
    // A clip that is not a number.
    let nowhere = Rectangle::new(Point::new(f32::NAN, 0.0), Size::new(80.0, 80.0));
    renderer.draw_cached(&cache, bounds, bounds, nowhere, plain());
    renderer.draw_frosted(
        &cache,
        bounds,
        nowhere,
        Transform::IDENTITY,
        1.0,
        glass(4.0),
    );
    let _ = renderer.screenshot(WIDE, 1.0, Color::WHITE);
}

/// Records a 4 x 4 px texture with a hard interior edge: the left half red,
/// the right half black. A uniform texture would reconstruct identically under
/// every kernel (they all sum to 1), so a filtering test needs structure.
fn record_edge(renderer: &mut Renderer, cache: &TextureCache) -> Record {
    renderer.record(cache, TEXTURE, 1.0, |r| {
        r.fill_quad(
            Quad {
                bounds: Rectangle::new(Point::new(0.0, 0.0), Size::new(2.0, 4.0)),
                ..Quad::default()
            },
            Color::from_rgb(1.0, 0.0, 0.0),
        );
        r.fill_quad(
            Quad {
                bounds: Rectangle::new(Point::new(2.0, 0.0), Size::new(2.0, 4.0)),
                ..Quad::default()
            },
            Color::BLACK,
        );
    })
}

#[cfg(feature = "tiny-skia")]
mod tiny_skia {
    use std::cell::Cell;

    use super::*;
    use iced_texture_cache::testing::headless_tiny_skia;

    /// Red over white at 50 %: full red, half green and blue. A BGRA swizzle
    /// bug would put the 255 in the blue channel; a premultiply bug would
    /// darken red.
    fn assert_half_red(px: [u8; 4]) {
        assert!(px[0] >= 250, "red channel: {px:?}");
        assert!(
            (120..=136).contains(&px[1]) && (120..=136).contains(&px[2]),
            "half white: {px:?}"
        );
        assert_eq!(px[3], 255, "opaque canvas: {px:?}");
    }

    /// The software backend runs the shader's Catmull-Rom: a quarter-pixel
    /// offset sharpens the edge past the single bilinear tap, and `Snap`
    /// (composited where it is told) matches that tap. It used to degrade
    /// to bilinear here.
    #[test]
    fn the_filter_tiers_reconstruct_a_sub_pixel_offset_differently() {
        const OFFSET: f32 = 0.25;
        const EDGE: (u32, u32) = (4, 4);

        let mut renderer = headless_tiny_skia();
        let cache = TextureCache::new();
        assert_eq!(record_edge(&mut renderer, &cache), Record::Fresh);

        let aligned = composite_with(&mut renderer, &cache, 1.0, FilterQuality::Bilinear, 0.0);
        let bilinear = composite_with(&mut renderer, &cache, 1.0, FilterQuality::Bilinear, OFFSET);
        let catmull_rom = composite_with(
            &mut renderer,
            &cache,
            1.0,
            FilterQuality::CatmullRom,
            OFFSET,
        );

        let blend = pixel(&bilinear, EDGE.0, EDGE.1);
        assert!(
            blend[0] > 0 && blend[0] < 255,
            "no sub-pixel phase: {blend:?}"
        );
        assert_ne!(bilinear, aligned);
        let sharp = pixel(&catmull_rom, EDGE.0, EDGE.1);
        assert!(
            sharp[0] < blend[0],
            "Catmull-Rom did not sharpen the edge: {sharp:?} vs {blend:?}"
        );
    }

    /// At integer phase every tier is one exact tap.
    #[test]
    fn an_aligned_composite_is_identical_across_the_tiers() {
        let mut renderer = headless_tiny_skia();
        let cache = TextureCache::new();
        assert_eq!(record_edge(&mut renderer, &cache), Record::Fresh);

        let bilinear = composite_with(&mut renderer, &cache, 1.0, FilterQuality::Bilinear, 0.0);
        for filter in [FilterQuality::CatmullRom, FilterQuality::Snap] {
            let shot = composite_with(&mut renderer, &cache, 1.0, filter, 0.0);
            assert_eq!(shot, bilinear, "{filter:?} changed a pixel-aligned frame");
        }
    }

    #[test]
    fn the_helper_is_a_software_renderer_at_scale_one() {
        let renderer = headless_tiny_skia();
        assert_eq!(renderer.backend(), Backend::TinySkia);
        assert_eq!(renderer.scale_factor(), 1.0);
    }

    #[test]
    fn a_recorded_red_quad_composites_red_with_the_given_opacity() {
        let mut renderer = headless_tiny_skia();
        let cache = TextureCache::new();

        assert_eq!(record_red(&mut renderer, &cache, 1.0), Record::Fresh);

        let half = composite(&mut renderer, &cache, 0.5);
        assert_half_red(pixel(&half, 3, 3));
        assert_eq!(pixel(&half, 0, 0), WHITE, "outside the composite");
        assert_eq!(pixel(&half, 7, 7), WHITE, "outside the composite");

        let full = composite(&mut renderer, &cache, 1.0);
        assert_red(pixel(&full, 2, 2));
        assert_red(pixel(&full, 5, 5));
        assert_eq!(pixel(&full, 6, 6), WHITE, "the texture is 4 px wide");
    }

    #[test]
    fn nan_or_non_positive_opacity_draws_nothing_and_large_opacity_is_clamped() {
        let mut renderer = headless_tiny_skia();
        let cache = TextureCache::new();
        assert_eq!(record_red(&mut renderer, &cache, 1.0), Record::Fresh);

        assert_eq!(
            pixel(&composite(&mut renderer, &cache, f32::NAN), 3, 3),
            WHITE
        );
        assert_eq!(pixel(&composite(&mut renderer, &cache, 0.0), 3, 3), WHITE);
        assert_eq!(pixel(&composite(&mut renderer, &cache, -1.0), 3, 3), WHITE);
        assert_red(pixel(&composite(&mut renderer, &cache, 7.0), 3, 3));
    }

    #[test]
    fn a_valid_texture_is_reused_until_invalidated() {
        let mut renderer = headless_tiny_skia();
        let cache = TextureCache::new();

        assert_eq!(record_red(&mut renderer, &cache, 1.0), Record::Fresh);
        assert_eq!(record_red(&mut renderer, &cache, 1.0), Record::Reused);
        assert_eq!(cache.record_count(), 1);

        cache.invalidate();
        assert_eq!(record_red(&mut renderer, &cache, 1.0), Record::Fresh);
        assert_eq!(cache.record_count(), 2);

        // A size change re-records too, and the new content is what shows.
        let ran = Cell::new(false);
        let record = renderer.record(&cache, Size::new(5, 5), 1.0, |_| ran.set(true));
        assert_eq!(record, Record::Fresh);
        assert!(ran.get());
        assert_eq!(cache.record_count(), 3);
    }

    #[test]
    fn oversize_requests_are_uncacheable_and_never_run_the_closure() {
        let mut renderer = headless_tiny_skia();
        let cache = TextureCache::new();
        let ran = Cell::new(false);

        let per_side = renderer.record(&cache, Size::new(16_385, 1), 1.0, |_| ran.set(true));
        assert_eq!(per_side, Record::Uncacheable);

        let bytes = renderer.record(&cache, Size::new(16_384, 16_384), 1.0, |_| ran.set(true));
        assert_eq!(bytes, Record::Uncacheable, "1 GiB exceeds the 256 MiB cap");

        assert!(!ran.get(), "an uncacheable request never runs the closure");
        assert_eq!(cache.record_count(), 0);
        assert!(!cache.is_invalidated(), "the flag is consumed anyway");

        // Nothing to composite.
        assert_eq!(pixel(&composite(&mut renderer, &cache, 1.0), 3, 3), WHITE);

        // A fitting request recovers.
        assert_eq!(record_red(&mut renderer, &cache, 1.0), Record::Fresh);
        assert_red(pixel(&composite(&mut renderer, &cache, 1.0), 3, 3));
    }

    #[test]
    fn screenshot_sets_the_recording_scale_factor() {
        let mut renderer = headless_tiny_skia();
        let cache = TextureCache::new();

        assert_eq!(renderer.scale_factor(), 1.0);
        let _ = renderer.screenshot(CANVAS, 2.0, Color::WHITE);
        assert_eq!(renderer.scale_factor(), 2.0);

        // Recording at the renderer's scale works, and a scale change re-records.
        let scale = renderer.scale_factor();
        assert_eq!(record_red(&mut renderer, &cache, scale), Record::Fresh);
        assert_eq!(record_red(&mut renderer, &cache, scale), Record::Reused);
        assert_eq!(record_red(&mut renderer, &cache, 1.0), Record::Fresh);
        assert_eq!(cache.record_count(), 2);
    }

    #[test]
    fn a_nested_record_is_baked_into_the_outer_texture() {
        let mut renderer = headless_tiny_skia();
        let outer = TextureCache::new();
        let inner = TextureCache::new();
        let quad = Rectangle::with_size(Size::new(4.0, 4.0));

        let record = renderer.record(&outer, TEXTURE, 1.0, |r| {
            assert_eq!(record_red(r, &inner, 1.0), Record::Fresh);
            r.draw_cached(
                &inner,
                quad,
                quad,
                quad,
                Composite::new(FilterQuality::Bilinear),
            );
        });
        assert_eq!(record, Record::Fresh);
        assert_eq!((outer.record_count(), inner.record_count()), (1, 1));

        assert_red(pixel(&composite(&mut renderer, &outer, 1.0), 3, 3));
    }

    #[test]
    fn dropping_every_handle_frees_the_texture_at_the_next_frame_boundary() {
        // Observable only indirectly through the public API: a new cache with
        // a fresh identity records afresh, and the old one's texture cannot be
        // composited any more because there is no handle to name it. The
        // store-level assertion lives in `record.rs` (`store_tests`).
        let mut renderer = headless_tiny_skia();
        let cache = TextureCache::new();
        assert_eq!(record_red(&mut renderer, &cache, 1.0), Record::Fresh);
        drop(cache);
        let _ = renderer.screenshot(CANVAS, 1.0, Color::WHITE); // frame boundary
        let again = TextureCache::new();
        assert_eq!(record_red(&mut renderer, &again, 1.0), Record::Fresh);
        assert_red(pixel(&composite(&mut renderer, &again, 1.0), 3, 3));
    }
    #[test]
    fn a_radius_past_half_the_rectangle_is_clamped_to_a_circle() {
        let mut renderer = headless_tiny_skia();
        let cache = TextureCache::new();
        assert_eq!(record_red(&mut renderer, &cache, 1.0), Record::Fresh);
        assert_clamped_to_a_circle(&composite_pill(&mut renderer, &cache));
    }

    /// Growing the radius by the padding and rounding the padded texture
    /// kept the content's corner pixel whole at a small radius.
    #[test]
    fn a_rounded_corner_is_cut_on_the_content_not_the_padding() {
        assert_corner_cut_on_the_content(&mut headless_tiny_skia());
    }

    /// The cut was reused by crop and radius alone, so a pane that grew
    /// past its source kept the previous pane's corners.
    #[test]
    fn an_overhanging_pane_does_not_reuse_the_last_corners() {
        assert_an_overhanging_pane_is_recut(&mut headless_tiny_skia());
    }

    /// Placements were stored through the composite's own transform only,
    /// so a source inside a scrolled or translated ancestor was looked for
    /// where it was not.
    #[test]
    fn glass_finds_a_source_moved_by_an_ancestor() {
        assert_glass_finds_a_translated_source(&mut headless_tiny_skia());
    }

    /// The backdrop is matched on screen and must not then be translated
    /// a second time by the ancestor it is drawn inside.
    #[test]
    fn glass_inside_an_ancestor_is_translated_once() {
        assert_translated_glass_is_drawn_once_translated(&mut headless_tiny_skia());
    }

    /// The cut was keyed by the logical radius, so glass over a source
    /// drawn at another size reused a mask with the wrong radius in texels.
    #[test]
    fn a_rescaled_pane_does_not_reuse_the_last_corners() {
        assert_a_rescaled_pane_is_recut(headless_tiny_skia(), headless_tiny_skia());
    }

    /// Radii were picked by quadrant, so an arc past the midpoint stopped
    /// there and left opaque pixels outside the requested corner.
    #[test]
    fn a_corner_past_the_midpoint_is_cut_along_its_whole_arc() {
        assert_a_corner_is_cut_across_its_full_extent(&mut headless_tiny_skia());
    }

    #[test]
    fn a_fractional_edge_keeps_its_coverage() {
        assert_a_fractional_edge_keeps_its_coverage(&composite_at_a_fractional_position(
            &mut headless_tiny_skia(),
        ));
    }

    #[test]
    fn a_fractional_edge_matches_the_reference() {
        assert_a_fractional_edge_matches_the_reference(&mut headless_tiny_skia());
    }

    /// A rotated source was placed by its bounding rectangle, so the glass
    /// stretched it upright and showed it in its original orientation.
    #[test]
    fn glass_follows_a_turned_source() {
        assert_glass_follows_a_turned_source(&mut headless_tiny_skia());
    }

    #[test]
    fn turned_glass_reads_its_turned_source() {
        assert_turned_glass_reads_its_turned_source(&mut headless_tiny_skia());
    }

    /// The masks scaled their distance by the smaller of the two axes'
    /// scales, so a mask stretched ten times across ramped over ten device
    /// pixels at its sides.
    #[test]
    fn a_stretched_corner_mask_ramps_across_one_device_pixel() {
        assert_a_stretched_mask_ramps_across_one_device_pixel(
            &stretched_rounded_composite(&mut headless_tiny_skia()),
            blending::Space::Encoded,
        );
    }

    #[test]
    fn stretched_glass_ramps_across_one_device_pixel() {
        assert_a_stretched_mask_ramps_across_one_device_pixel(
            &stretched_glass(&mut headless_tiny_skia()),
            blending::Space::Encoded,
        );
    }

    /// Both stretched draws, exactly, in encoded bytes (takeover 36).
    #[test]
    fn stretched_masks_match_the_reference() {
        assert_stretched_masks_match_the_reference(&mut headless_tiny_skia());
    }

    /// Glass over a turned source, exactly, in encoded bytes (takeover 37).
    #[test]
    fn glass_over_a_turned_source_matches_the_reference() {
        assert_glass_over_a_turned_source_matches_the_reference(&mut headless_tiny_skia());
    }

    #[test]
    fn a_canonical_derivative_goes_with_its_glass() {
        assert_a_canonical_derivative_goes_with_its_glass(&mut headless_tiny_skia());
    }

    #[test]
    fn still_panes_over_one_source_resample_once() {
        assert_still_panes_over_one_source_resample_once(&mut headless_tiny_skia());
    }

    /// The nearest edge was chosen by distance in layout units, so at a
    /// stretched pane's corner the side edge won where the top edge is
    /// nearer on screen.
    #[test]
    fn equivalent_panes_agree_at_their_corners() {
        assert_equivalent_panes_agree(&mut headless_tiny_skia());
    }

    #[test]
    fn extreme_maps_draw_safely() {
        assert_extreme_maps_draw_safely(&mut headless_tiny_skia());
    }

    #[test]
    fn an_identity_composite_never_rounds() {
        assert_an_identity_composite_never_rounds(&mut headless_tiny_skia());
    }
}

#[cfg(feature = "wgpu")]
mod wgpu {
    use super::*;
    use iced_core::{Font, Pixels};

    fn headless_wgpu() -> Renderer {
        iced_test::futures::futures::executor::block_on(<Renderer as Headless>::new(
            Font::DEFAULT,
            Pixels(16.0),
            Some("wgpu"),
        ))
        .expect("a GPU adapter is available")
    }

    /// Blending happens in linear light on wgpu (gamma-correct colour, the
    /// only contract), so only gamma-agnostic properties are asserted here.
    fn assert_half_red_any_gamma(px: [u8; 4]) {
        assert!(px[0] >= 250, "red channel: {px:?}");
        assert_eq!(px[1], px[2], "green and blue agree: {px:?}");
        assert!((100..=200).contains(&px[1]), "half-mixed: {px:?}");
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_recorded_red_quad_composites_red_with_the_given_opacity() {
        let mut renderer = headless_wgpu();
        assert_eq!(renderer.backend(), Backend::Wgpu);
        let cache = TextureCache::new();

        assert_eq!(record_red(&mut renderer, &cache, 1.0), Record::Fresh);
        assert_half_red_any_gamma(pixel(&composite(&mut renderer, &cache, 0.5), 3, 3));
        assert_red(pixel(&composite(&mut renderer, &cache, 1.0), 3, 3));
        assert_eq!(pixel(&composite(&mut renderer, &cache, 1.0), 0, 0), WHITE);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn an_identity_composite_never_rounds() {
        assert_an_identity_composite_never_rounds(&mut headless_wgpu());
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_valid_texture_is_reused_until_invalidated() {
        let mut renderer = headless_wgpu();
        let cache = TextureCache::new();
        assert_eq!(record_red(&mut renderer, &cache, 1.0), Record::Fresh);
        assert_eq!(record_red(&mut renderer, &cache, 1.0), Record::Reused);
        cache.invalidate();
        assert_eq!(record_red(&mut renderer, &cache, 1.0), Record::Fresh);
        assert_eq!(cache.record_count(), 2);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn screenshot_sets_the_recording_scale_factor() {
        let mut renderer = headless_wgpu();
        let _ = renderer.screenshot(CANVAS, 2.0, Color::WHITE);
        assert_eq!(renderer.scale_factor(), 2.0);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_nested_record_is_baked_into_the_outer_texture() {
        let mut renderer = headless_wgpu();
        let outer = TextureCache::new();
        let inner = TextureCache::new();
        let quad = Rectangle::with_size(Size::new(4.0, 4.0));

        let record = renderer.record(&outer, TEXTURE, 1.0, |r| {
            assert_eq!(record_red(r, &inner, 1.0), Record::Fresh);
            r.draw_cached(
                &inner,
                quad,
                quad,
                quad,
                Composite::new(FilterQuality::Bilinear),
            );
        });
        assert_eq!(record, Record::Fresh);
        assert_red(pixel(&composite(&mut renderer, &outer, 1.0), 3, 3));
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn two_textures_for_one_cache_in_a_frame_draw_their_own_content() {
        // G-008: the bindings are keyed by texture, not by cache id, so a
        // re-record at another size within one frame composites the right
        // texture at each place.
        let mut renderer = headless_wgpu();
        let cache = TextureCache::new();
        renderer.reset(canvas());

        assert_eq!(record_red(&mut renderer, &cache, 1.0), Record::Fresh);
        let bounds = Rectangle::new(Point::new(0.0, 0.0), Size::new(4.0, 4.0));
        renderer.draw_cached(
            &cache,
            bounds,
            bounds,
            canvas(),
            Composite::new(FilterQuality::Bilinear),
        );

        // Same cache, new size: a new texture, blue this time.
        let record = renderer.record(&cache, Size::new(2, 2), 1.0, |r| {
            r.fill_quad(
                Quad {
                    bounds: Rectangle::with_size(Size::new(2.0, 2.0)),
                    ..Quad::default()
                },
                Color::from_rgb(0.0, 0.0, 1.0),
            );
        });
        assert_eq!(record, Record::Fresh);
        let bounds = Rectangle::new(Point::new(6.0, 6.0), Size::new(2.0, 2.0));
        renderer.draw_cached(
            &cache,
            bounds,
            bounds,
            canvas(),
            Composite::new(FilterQuality::Bilinear),
        );

        let shot = renderer.screenshot(CANVAS, 1.0, Color::WHITE);
        assert_red(pixel(&shot, 1, 1));
        let blue = pixel(&shot, 7, 7);
        assert!(
            blue[2] >= 250 && blue[0] <= 3 && blue[1] <= 3,
            "blue: {blue:?}"
        );
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_genie_draws_nothing_past_its_anchor() {
        use iced_texture_cache::{Genie, GenieShape, Warp};

        // The 4 x 4 texture stands for a 2 x 2 content with a pixel of
        // bleed on every side, composited at (2, 2): the content's top-left
        // corner, the anchor, is at (3, 3) and the padding above it is row
        // 2. Rows that have travelled through the anchor must not be drawn
        // there, and fully collapsed nothing must be drawn at all.
        let mut renderer = headless_wgpu();
        let cache = TextureCache::new();
        assert_eq!(record_red(&mut renderer, &cache, 1.0), Record::Fresh);
        let bounds = Rectangle::new(Point::new(2.0, 2.0), Size::new(4.0, 4.0));
        let content = Rectangle::new(Point::new(3.0, 3.0), Size::new(2.0, 2.0));
        let mut composite = |progress: f32, corner_radius: f32| {
            renderer.reset(canvas());
            renderer.draw_cached(
                &cache,
                bounds,
                content,
                canvas(),
                Composite::new(FilterQuality::Bilinear)
                    .corners(corner_radius)
                    .warp(Warp::Genie(Genie::new(progress, GenieShape::default()))),
            );
            renderer.screenshot(CANVAS, 1.0, Color::WHITE)
        };

        for corner_radius in [0.0, 8.0] {
            let gone = composite(0.0, corner_radius);
            for y in 0..CANVAS.height {
                for x in 0..CANVAS.width {
                    assert_eq!(
                        pixel(&gone, x, y),
                        WHITE,
                        "radius {corner_radius}: collapsed content at ({x}, {y})"
                    );
                }
            }
        }

        let half = composite(0.5, 0.0);
        assert_red(pixel(&half, 3, 3));
        assert_eq!(pixel(&half, 3, 2), WHITE, "a consumed row past the anchor");
        assert_eq!(pixel(&half, 2, 3), WHITE, "the padding beside the anchor");
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_rounded_content_shape_crops_a_transformed_composite() {
        // How `Cached::morph` draws: the whole 4 x 4 texture under a
        // transform, with the content shape set to the part that should
        // show. Here that is the middle two columns, scaled 2x onto x 2..6;
        // the texture's outer columns would land on x 0..2 and 6..8, and
        // the rounded mask on the shape must cut them away even though the
        // clip is the whole canvas.
        let mut renderer = headless_wgpu();
        let cache = TextureCache::new();
        assert_eq!(record_red(&mut renderer, &cache, 1.0), Record::Fresh);
        renderer.reset(canvas());
        let bounds = Rectangle::with_size(Size::new(4.0, 4.0));
        let crop = Rectangle::new(Point::new(1.0, 0.0), Size::new(2.0, 4.0));
        renderer.draw_cached(
            &cache,
            bounds,
            crop,
            canvas(),
            Composite::new(FilterQuality::Bilinear)
                .corners(0.5)
                .transform(
                    iced_core::Transformation::translate(2.0, 0.0)
                        * iced_core::Transformation::scale(2.0)
                        * iced_core::Transformation::translate(-1.0, 0.0),
                ),
        );
        let shot = renderer.screenshot(CANVAS, 1.0, Color::WHITE);

        assert_red(pixel(&shot, 4, 4));
        assert_eq!(pixel(&shot, 0, 4), WHITE, "left of the crop");
        assert_eq!(pixel(&shot, 7, 4), WHITE, "right of the crop");
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn the_filter_tiers_reconstruct_a_sub_pixel_offset_differently() {
        // The composite's viewport is set from unsnapped bounds, so a
        // fractional offset reaches the fragment shader as sub-pixel phase.
        // Each tier must then do something different with it.
        //
        // The offset is a quarter pixel, not a half: at phase ½ the two
        // outer Catmull-Rom taps of a step edge read the same values as
        // their neighbours, so the negative lobes (-1/16) cancel the boost
        // (9/16) exactly and the kernel *does* reduce to the bilinear
        // midpoint. Every other phase separates them.
        const OFFSET: f32 = 0.25;
        /// The pixel the edge falls in once the composite is offset.
        const EDGE: (u32, u32) = (4, 4);

        let mut renderer = headless_wgpu();
        let cache = TextureCache::new();
        assert_eq!(record_edge(&mut renderer, &cache), Record::Fresh);

        let aligned = composite_with(&mut renderer, &cache, 1.0, FilterQuality::Bilinear, 0.0);
        let bilinear = composite_with(&mut renderer, &cache, 1.0, FilterQuality::Bilinear, OFFSET);
        let catmull_rom = composite_with(
            &mut renderer,
            &cache,
            1.0,
            FilterQuality::CatmullRom,
            OFFSET,
        );
        let snapped = composite_with(&mut renderer, &cache, 1.0, FilterQuality::Snap, OFFSET);

        // The offset is real: it lands the edge between two texels, which an
        // aligned composite never does.
        let blend = pixel(&bilinear, EDGE.0, EDGE.1);
        assert!(
            blend[0] > 0 && blend[0] < 255,
            "sub-pixel phase never reached the shader: {blend:?}"
        );
        assert_ne!(bilinear, aligned);

        // Catmull-Rom's negative lobes overshoot, pulling the transition
        // pixel further towards the dark side than the single tap does: that
        // overshoot is what keeps a moving edge looking sharp.
        let sharp = pixel(&catmull_rom, EDGE.0, EDGE.1);
        assert!(
            sharp[0] < blend[0],
            "the bicubic path did not sharpen the edge: {sharp:?} vs {blend:?}"
        );

        // `Snap` composites the bounds it is handed — snapping is the
        // caller's job — and reads the one texel each pixel's centre falls
        // in (D45, D55.2: `Composite::new(Snap)` is explicit): a quarter
        // pixel on, the edge pixel's centre still falls in the texel it fell
        // in aligned, with no blend.
        assert_eq!(
            pixel(&snapped, EDGE.0, EDGE.1),
            pixel(&aligned, EDGE.0, EDGE.1),
            "Snap must read the nearest texel"
        );
        assert_ne!(snapped, bilinear, "Snap must not blend");
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn an_aligned_composite_is_identical_across_the_tiers() {
        // At integer phase Catmull-Rom collapses to one exact tap, so a
        // resting frame must not depend on the tier at all.
        let mut renderer = headless_wgpu();
        let cache = TextureCache::new();
        assert_eq!(record_edge(&mut renderer, &cache), Record::Fresh);

        let bilinear = composite_with(&mut renderer, &cache, 1.0, FilterQuality::Bilinear, 0.0);

        for filter in [FilterQuality::CatmullRom, FilterQuality::Snap] {
            let shot = composite_with(&mut renderer, &cache, 1.0, filter, 0.0);
            assert_eq!(shot, bilinear, "{filter:?} changed a pixel-aligned frame");
        }
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn changing_the_filter_does_not_re_record() {
        // The tier only affects the composite, so it must not be part of the
        // key that decides whether a texture is still valid.
        let mut renderer = headless_wgpu();
        let cache = TextureCache::new();
        assert_eq!(record_red(&mut renderer, &cache, 1.0), Record::Fresh);

        for filter in [
            FilterQuality::CatmullRom,
            FilterQuality::Bilinear,
            FilterQuality::Snap,
        ] {
            assert_eq!(record_red(&mut renderer, &cache, 1.0), Record::Reused);
            let _ = composite_with(&mut renderer, &cache, 1.0, filter, 0.5);
        }

        assert_eq!(cache.record_count(), 1);
    }
    /// The shader took the radii as given, and past half the rectangle its
    /// distance field turned inside out: the software backend drew a circle
    /// and the GPU drew nothing at all.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_radius_past_half_the_rectangle_is_clamped_to_a_circle() {
        let mut renderer = headless_wgpu();
        let cache = TextureCache::new();
        assert_eq!(record_red(&mut renderer, &cache, 1.0), Record::Fresh);
        assert_clamped_to_a_circle(&composite_pill(&mut renderer, &cache));
    }

    /// Growing the radius by the padding and rounding the padded texture
    /// kept the content's corner pixel whole at a small radius.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_rounded_corner_is_cut_on_the_content_not_the_padding() {
        assert_corner_cut_on_the_content(&mut headless_wgpu());
    }

    /// The cut was reused by crop and radius alone, so a pane that grew
    /// past its source kept the previous pane's corners.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn an_overhanging_pane_does_not_reuse_the_last_corners() {
        assert_an_overhanging_pane_is_recut(&mut headless_wgpu());
    }

    /// Placements were stored through the composite's own transform only,
    /// so a source inside a scrolled or translated ancestor was looked for
    /// where it was not.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn glass_finds_a_source_moved_by_an_ancestor() {
        assert_glass_finds_a_translated_source(&mut headless_wgpu());
    }

    /// The backdrop is matched on screen and must not then be translated
    /// a second time by the ancestor it is drawn inside.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn glass_inside_an_ancestor_is_translated_once() {
        assert_translated_glass_is_drawn_once_translated(&mut headless_wgpu());
    }

    /// The cut was keyed by the logical radius, so glass over a source
    /// drawn at another size reused a mask with the wrong radius in texels.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_rescaled_pane_does_not_reuse_the_last_corners() {
        assert_a_rescaled_pane_is_recut(headless_wgpu(), headless_wgpu());
    }

    /// Radii were picked by quadrant, so an arc past the midpoint stopped
    /// there and left opaque pixels outside the requested corner.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_corner_past_the_midpoint_is_cut_along_its_whole_arc() {
        assert_a_corner_is_cut_across_its_full_extent(&mut headless_wgpu());
    }

    /// The primitive was drawn over the quad's exact device rectangle when
    /// the map kept it axis-aligned, so the outer half of the shader's edge
    /// ramp — the pixel a fractional edge only partly covers — was never
    /// rasterised, and that pixel stayed white where the software backend
    /// drew 30 % red.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_fractional_edge_keeps_its_coverage() {
        assert_a_fractional_edge_keeps_its_coverage(&composite_at_a_fractional_position(
            &mut headless_wgpu(),
        ));
    }

    /// A rotated source was placed by its bounding rectangle, so the glass
    /// stretched it upright and showed it in its original orientation.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn glass_follows_a_turned_source() {
        assert_glass_follows_a_turned_source(&mut headless_wgpu());
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn turned_glass_reads_its_turned_source() {
        assert_turned_glass_reads_its_turned_source(&mut headless_wgpu());
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_stretched_corner_mask_ramps_across_one_device_pixel() {
        assert_a_stretched_mask_ramps_across_one_device_pixel(
            &stretched_rounded_composite(&mut headless_wgpu()),
            blending::Space::Linear,
        );
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn stretched_glass_ramps_across_one_device_pixel() {
        assert_a_stretched_mask_ramps_across_one_device_pixel(
            &stretched_glass(&mut headless_wgpu()),
            blending::Space::Linear,
        );
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn equivalent_panes_agree_at_their_corners() {
        assert_equivalent_panes_agree(&mut headless_wgpu());
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn extreme_maps_draw_safely() {
        assert_extreme_maps_draw_safely(&mut headless_wgpu());
    }

    /// Both stretched draws, exactly, in linear light (takeover 36: was
    /// `the_backends_agree_on_stretched_masks`, CPU vs GPU within 8).
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn stretched_masks_match_the_reference() {
        assert_stretched_masks_match_the_reference(&mut headless_wgpu());
    }

    /// Glass over a turned source, exactly, in linear light (takeover 37:
    /// was `the_backends_agree_on_glass_over_a_turned_source`, CPU vs GPU
    /// within 8).
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn glass_over_a_turned_source_matches_the_reference() {
        assert_glass_over_a_turned_source_matches_the_reference(&mut headless_wgpu());
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_canonical_derivative_goes_with_its_glass() {
        assert_a_canonical_derivative_goes_with_its_glass(&mut headless_wgpu());
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_fractional_edge_matches_the_reference() {
        assert_a_fractional_edge_matches_the_reference(&mut headless_wgpu());
    }
}
