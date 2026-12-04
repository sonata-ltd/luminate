//! `Layer::filter` end to end on the software backend: a layer's picture
//! filtered, composited, read back, against `filter_reference` (the
//! independent `f64` chain) and the measured browser cases.

#![cfg(feature = "tiny-skia")]
// Test geometry: a few hundred pixels; sizes convert without wrapping.
#![allow(clippy::cast_possible_wrap, clippy::cast_sign_loss)]

use std::time::Duration;

use filter_reference as reference;
use iced::advanced::Renderer as _;
use iced::advanced::renderer::Headless;
use iced::advanced::{clipboard, renderer};
use iced::time::Instant;
use iced::{Color, Event, Rectangle, Size, Vector, mouse, window};
use iced_animate::filter::{DropShadow, Filter, FilterList};
use iced_animate::values::Length;
use iced_animate::widget::shape;
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::testing::headless_tiny_skia;
use iced_texture_cache::{FilterQuality, Renderer, layer};
use iced_texture_cache::{container, stack};

type El<'a> = iced_texture_cache::Element<'a, ()>;

#[derive(Clone, Copy, PartialEq, Eq)]
enum ReaderPath {
    Snapshot,
    Legacy,
}

struct CompositionRuns(bool);

impl CompositionRuns {
    fn select(path: ReaderPath) -> Self {
        let previous = iced_texture_cache::testing::composition_runs_enabled();
        iced_texture_cache::testing::composition_runs(path == ReaderPath::Snapshot);
        Self(previous)
    }
}

impl Drop for CompositionRuns {
    fn drop(&mut self) {
        iced_texture_cache::testing::composition_runs(self.0);
    }
}

/// The supported direct protocol retains its live filtered-source contract;
/// public Frosted instead selects the previous raw source publication.
struct DirectGlass {
    source: iced_texture_cache::TextureCache,
    size: Size,
}

impl iced::advanced::Widget<(), iced::Theme, Renderer> for DirectGlass {
    fn size(&self) -> Size<iced::Length> {
        Size::new(self.size.width.into(), self.size.height.into())
    }

    fn layout(
        &mut self,
        _tree: &mut iced::advanced::widget::Tree,
        _renderer: &Renderer,
        limits: &iced::advanced::layout::Limits,
    ) -> iced::advanced::layout::Node {
        iced::advanced::layout::atomic(limits, self.size.width, self.size.height)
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
        use iced_texture_cache::TextureRenderer as _;
        let bounds = layout.bounds();
        if let Some(clip) = bounds.intersection(viewport) {
            renderer.draw_frosted_in_viewport(
                &self.source,
                bounds,
                clip,
                iced_texture_cache::transform::Transform::IDENTITY,
                1.0,
                iced_texture_cache::Frost {
                    radius: 2.0,
                    corners: 0.0.into(),
                    filter: FilterList::none(),
                },
            );
        }
    }
}

fn filter_reader(
    source: &iced_texture_cache::TextureCache,
    size: Size,
    path: ReaderPath,
) -> El<'static> {
    match path {
        ReaderPath::Snapshot => iced_texture_cache::frosted(source.clone())
            .radius(2.0)
            .width(size.width)
            .height(size.height)
            .into(),
        ReaderPath::Legacy => iced::Element::new(DirectGlass {
            source: source.clone(),
            size,
        }),
    }
}

fn reader_filter_runs(renderer: &Renderer, path: ReaderPath) -> u64 {
    match path {
        ReaderPath::Snapshot => {
            iced_texture_cache::testing::canonical_software_backdrop_filter_runs()
                + iced_texture_cache::testing::canonical_gpu_backdrop_filter_runs()
        }
        ReaderPath::Legacy => iced_texture_cache::testing::blur_count(renderer),
    }
}

/// Draws `root` in a window of `size` at scale 1 and reads it back over
/// white.
fn shot(renderer: &mut Renderer, root: El<'_>, size: Size) -> Vec<u8> {
    shot_over(renderer, root, size, Color::WHITE)
}

/// [`shot`] read back over `background`.
fn shot_over(renderer: &mut Renderer, root: El<'_>, size: Size, background: Color) -> Vec<u8> {
    shot_over_then(renderer, root, size, background, |_| {})
}

/// [`shot_over`], calling `after` with the renderer after each frame, before
/// the interface (and the layers' textures with it) is dropped.
fn shot_over_then(
    renderer: &mut Renderer,
    root: El<'_>,
    size: Size,
    background: Color,
    mut after: impl FnMut(&Renderer),
) -> Vec<u8> {
    let mut ui: UserInterface<'_, (), iced::Theme, Renderer> =
        UserInterface::build(root, size, user_interface::Cache::default(), renderer);
    let now = Instant::now() + Duration::from_millis(16);
    let _ = ui.update(
        &[Event::Window(window::Event::RedrawRequested(now))],
        mouse::Cursor::Unavailable,
        renderer,
        &mut clipboard::Null,
        &mut Vec::new(),
    );
    let mut out = Vec::new();
    for _ in 0..2 {
        renderer.reset(Rectangle::with_size(size));
        ui.draw(
            renderer,
            &iced::Theme::Light,
            &renderer::Style {
                text_color: Color::BLACK,
            },
            mouse::Cursor::Unavailable,
        );
        out = renderer.screenshot(
            Size::new(size.width as u32, size.height as u32),
            1.0,
            background,
        );
        after(renderer);
    }
    out
}

fn pixel(shot: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
    let at = ((y * width + x) * 4) as usize;
    [shot[at], shot[at + 1], shot[at + 2], shot[at + 3]]
}

/// A `size`-pixel square of `color` at (`x`, `y`) in the window, filtered.
fn square(size: f32, color: Color, at: Vector, filter: FilterList) -> El<'static> {
    // Bilinear: the backends' default composite tiers differ (wgpu's is the
    // adapter's), and the composite's kernel is not what is measured here.
    container(
        layer(shape().width(size).height(size).fill(color))
            .filter_quality(FilterQuality::Bilinear)
            .filter(filter),
    )
    .padding(iced::Padding {
        top: at.y,
        left: at.x,
        right: 0.0,
        bottom: 0.0,
    })
    .into()
}

fn rgb8(r: u8, g: u8, b: u8) -> Color {
    Color::from_rgb8(r, g, b)
}

/// A pointwise filter on a layer: the browsers' measured bytes (Chromium
/// exactly, here composited over white like the probe page).
#[test]
fn pointwise_filters_draw_the_measured_colours() {
    let mut renderer = headless_tiny_skia();
    let size = Size::new(40.0, 40.0);
    for (filters, color, want) in [
        (
            vec![Filter::HueRotate(iced::Degrees(90.0))],
            rgb8(200, 100, 50),
            [50, 146, 35],
        ),
        (
            vec![Filter::Saturate(2.0)],
            rgb8(200, 100, 50),
            [255, 82, 0],
        ),
        (
            vec![Filter::Brightness(2.0), Filter::Brightness(0.5)],
            rgb8(204, 102, 51),
            [128, 102, 51],
        ),
        (
            vec![Filter::Sepia(0.5)],
            rgb8(10, 200, 240),
            [107, 191, 190],
        ),
    ] {
        let root = square(
            20.0,
            color,
            Vector::new(10.0, 10.0),
            FilterList::new(filters.clone()),
        );
        let shot = shot(&mut renderer, root, size);
        let got = pixel(&shot, 40, 20, 20);
        for c in 0..3 {
            assert!(
                got[c].abs_diff(want[c]) <= 1,
                "{filters:?}: {got:?} vs {want:?}"
            );
        }
        // Outside the layer: untouched.
        assert_eq!(pixel(&shot, 40, 2, 2), [255, 255, 255, 255], "{filters:?}");
    }
}

/// A blur and a drop shadow on a layer against the reference's literal
/// chain on the same picture: every pixel within a step (the plan's bound
/// plus the final rounding).
#[test]
fn blurs_and_shadows_match_the_reference() {
    let mut renderer = headless_tiny_skia();
    let (w, h) = (80_u32, 60_u32);
    let block = 20_usize;
    let (bx, by) = (24_usize, 16_usize);
    let cases: Vec<(FilterList, Vec<reference::Function>)> = vec![
        (
            FilterList::new([Filter::Blur(Length::px(3.0))]),
            vec![reference::Function::Blur(3.0)],
        ),
        (
            FilterList::new([Filter::Blur(Length::px(7.5))]),
            vec![reference::Function::Blur(7.5)],
        ),
        (
            FilterList::new([Filter::DropShadow(
                DropShadow::new(Vector::new(6.0, 4.5), Color::from_rgba(0.0, 0.0, 1.0, 0.5))
                    .with_blur(Length::px(2.0)),
            )]),
            vec![reference::Function::DropShadow {
                dx: 6.0,
                dy: 4.5,
                std_dev: 2.0,
                color: [0.0, 0.0, 1.0, 0.5],
            }],
        ),
    ];
    for (list, functions) in cases {
        let root = square(
            block as f32,
            Color::from_rgba(0.8, 0.2, 0.1, 1.0),
            Vector::new(bx as f32, by as f32),
            list.clone(),
        );
        let shot = shot(&mut renderer, root, Size::new(w as f32, h as f32));
        let mut source = reference::Image::new(w as usize, h as usize);
        for y in by..by + block {
            for x in bx..bx + block {
                source.set(x, y, [0.8, 0.2, 0.1, 1.0]);
            }
        }
        let want = reference::apply(&source, &functions);
        let mut worst = 0_u8;
        for y in 0..h {
            for x in 0..w {
                let p = want.at(i64::from(x), i64::from(y));
                let over: [u8; 3] =
                    std::array::from_fn(|c| ((p[c] + (1.0 - p[3])) * 255.0).round() as u8);
                let got = pixel(&shot, w, x, y);
                for c in 0..3 {
                    worst = worst.max(got[c].abs_diff(over[c]));
                }
            }
        }
        assert!(worst <= 1, "{list:?}: worst {worst} steps");
    }
}

/// F9: the layer's corners cut its picture before the filter, so a drop
/// shadow follows the rounding (both browsers, `overflow: hidden` with
/// `border-radius`): the shadow's corner is not drawn, its edge is.
#[test]
fn a_shadow_follows_the_corners() {
    let mut renderer = headless_tiny_skia();
    let shadow = FilterList::new([Filter::DropShadow(DropShadow::new(
        Vector::new(20.0, 20.0),
        Color::BLACK,
    ))]);
    let root: El<'_> = container(
        layer(shape().width(30.0).height(30.0).fill(Color::WHITE))
            .border_radius(10.0)
            .filter(shadow),
    )
    .padding(10.0)
    .into();
    let shot = shot(&mut renderer, root, Size::new(80.0, 80.0));
    // The shadow spans (30, 30)–(60, 60), rounded by 10: its corner pixel
    // is outside the arc, a pixel in its middle edge inside.
    assert_eq!(pixel(&shot, 80, 58, 58)[..3], [255, 255, 255], "the corner");
    assert_eq!(pixel(&shot, 80, 58, 45)[..3], [0, 0, 0], "the edge");
}

/// The filter's ink overflow is drawn past the layer, also through a group
/// around it (its footprint grows by the extent), and the group's opacity
/// applies after the filter (both browsers: the shadow at half opacity).
#[test]
fn shadows_overflow_and_opacity_applies_after() {
    let mut renderer = headless_tiny_skia();
    let shadow = FilterList::new([Filter::DropShadow(DropShadow::new(
        Vector::new(25.0, 0.0),
        Color::from_rgb(0.0, 0.0, 1.0),
    ))]);
    let root: El<'_> = container(
        layer(stack![
            layer(
                shape()
                    .width(20.0)
                    .height(20.0)
                    .fill(Color::from_rgb(1.0, 0.0, 0.0))
            )
            .filter(shadow)
        ])
        .opacity(0.5),
    )
    .padding(10.0)
    .into();
    let shot = shot(&mut renderer, root, Size::new(80.0, 40.0));
    // Red at half opacity over white, and the blue shadow beside it at half
    // opacity, past the inner layer and its group's own box.
    let red = pixel(&shot, 80, 20, 20);
    let blue = pixel(&shot, 80, 45, 20);
    for (got, want) in [(red, [255, 128, 128]), (blue, [128, 128, 255])] {
        for c in 0..3 {
            assert!(got[c].abs_diff(want[c]) <= 1, "{got:?} vs {want:?}");
        }
    }
}

/// The scenes both backends draw: pointwise, blurs unreduced and reduced,
/// a shadow with a fractional offset, corners, a chain with a high gain.
/// `filtered` off: every list is `none` (what the scenes would draw
/// unfiltered).
#[cfg(feature = "wgpu")]
fn scenes(filtered: bool) -> Vec<(&'static str, El<'static>, Size)> {
    let orange = rgb8(200, 100, 50);
    let at = Vector::new(30.0, 20.0);
    let list = |filters: Vec<Filter>| {
        if filtered {
            FilterList::new(filters)
        } else {
            FilterList::none()
        }
    };
    vec![
        (
            "hue-rotate saturate",
            square(
                30.0,
                orange,
                at,
                list(vec![
                    Filter::HueRotate(iced::Degrees(130.0)),
                    Filter::Saturate(1.7),
                ]),
            ),
            Size::new(100.0, 80.0),
        ),
        (
            "blur 2.5",
            square(30.0, orange, at, list(vec![Filter::Blur(Length::px(2.5))])),
            Size::new(100.0, 80.0),
        ),
        (
            "blur 9 (reduced twice)",
            square(30.0, orange, at, list(vec![Filter::Blur(Length::px(9.0))])),
            Size::new(100.0, 80.0),
        ),
        (
            "blur 20 (reduced 4 times)",
            square(
                30.0,
                orange,
                Vector::new(70.0, 70.0),
                list(vec![Filter::Blur(Length::px(20.0))]),
            ),
            Size::new(180.0, 180.0),
        ),
        (
            "shadow",
            square(
                30.0,
                Color::from_rgba(0.2, 0.6, 0.9, 0.8),
                at,
                list(vec![Filter::DropShadow(
                    DropShadow::new(Vector::new(7.3, -3.6), Color::from_rgba(0.1, 0.0, 0.4, 0.7))
                        .with_blur(Length::px(3.2)),
                )]),
            ),
            Size::new(100.0, 80.0),
        ),
        (
            // Minified: the filtered picture reduced (Q6), not aliased. 61 px
            // (not 60): the square's right and bottom edges then lie on odd
            // texels of the filtered picture, so its halving averages orange
            // with the shadow, where the reduction's blending space shows. A
            // window tall enough to lay all 61 rows out, as its unminified
            // twin (`gpu::minified_twin`) lays them out.
            "minified shadow",
            container(
                layer(shape().width(61.0).height(61.0).fill(orange))
                    .filter_quality(FilterQuality::Bilinear)
                    .scale(0.35)
                    .filter(list(vec![Filter::DropShadow(
                        DropShadow::new(Vector::new(9.0, 6.0), Color::BLACK)
                            .with_blur(Length::px(2.0)),
                    )])),
            )
            .padding(10.0)
            .into(),
            Size::new(100.0, 100.0),
        ),
        (
            "blur then contrast 8",
            square(
                30.0,
                orange,
                at,
                list(vec![Filter::Blur(Length::px(4.0)), Filter::Contrast(8.0)]),
            ),
            Size::new(100.0, 80.0),
        ),
        (
            "corners and shadow",
            container(
                layer(shape().width(30.0).height(30.0).fill(orange))
                    .filter_quality(FilterQuality::Bilinear)
                    .border_radius(9.0)
                    .filter(list(vec![Filter::DropShadow(
                        DropShadow::new(Vector::new(12.0, 10.0), Color::BLACK)
                            .with_blur(Length::px(1.5)),
                    )])),
            )
            .padding(20.0)
            .into(),
            Size::new(100.0, 80.0),
        ),
    ]
}

#[cfg(feature = "wgpu")]
mod space;

#[cfg(feature = "wgpu")]
#[path = "space/reduce.rs"]
mod reduce;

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

    fn worst(a: &[u8], b: &[u8]) -> u8 {
        a.iter()
            .zip(b)
            .map(|(x, y)| x.abs_diff(*y))
            .max()
            .unwrap_or(0)
    }

    /// Review r1 #1 through a renderer: a filtered layer resized every frame
    /// while its blur animates leaves the store's filter pools within their
    /// budget after every frame, and empty once nothing is filtered for
    /// the pools' idle frames (the store's frame boundary ages them).
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn gpu_filter_pools_stay_bounded_while_a_blur_animates_and_resizes() {
        use iced_texture_cache::testing;
        let mut renderer = headless_wgpu();
        let size = Size::new(420.0, 420.0);
        let mut most = 0;
        for frame in 0..40_u16 {
            let side = 120.0 + 6.0 * f32::from(frame);
            let blur =
                FilterList::new(vec![Filter::Blur(Length::px(2.0 + 0.5 * f32::from(frame)))]);
            let _ = shot(
                &mut renderer,
                square(side, rgb8(200, 40, 20), Vector::new(30.0, 30.0), blur),
                size,
            );
            let bytes = testing::filter_pool_bytes(&renderer);
            most = most.max(bytes);
            assert!(
                bytes <= testing::FILTER_POOL_BUDGET,
                "frame {frame}: {bytes} bytes pooled"
            );
        }
        assert!(most > 0, "the blur ran on the GPU");
        // Each shot is two frame boundaries.
        for _ in 0..=testing::FILTER_POOL_IDLE_FRAMES / 2 {
            let _ = shot(
                &mut renderer,
                square(10.0, rgb8(0, 0, 0), Vector::ZERO, FilterList::none()),
                size,
            );
        }
        assert_eq!(testing::filter_pool_bytes(&renderer), 0);
    }

    /// Glass over a filtered layer on the GPU: its previous raw source,
    /// every way of drawing it, with an exact missing first publication.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn gpu_glass_over_a_filtered_layer_reads_the_previous_raw_picture() {
        assert_filtered_source_contracts(headless_wgpu, ReaderPath::Snapshot);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn gpu_legacy_glass_reads_the_live_filtered_picture() {
        assert_filtered_source_contracts(headless_wgpu, ReaderPath::Legacy);
    }

    /// Each backend draws every scene filtered: far from the scene
    /// unfiltered. (What it draws is checked per backend below; the old
    /// cross-backend comparison within a step was a contract difference
    /// under D62, takeover 36.)
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn both_backends_draw_the_scenes_filtered() {
        let mut software = headless_tiny_skia();
        let mut gpu = headless_wgpu();
        let filtered = scenes(true).into_iter().zip(scenes(true));
        let plain = scenes(false).into_iter().zip(scenes(false));
        for (((name, a, size), (_, b, _)), ((_, plain, _), (_, plain_cpu, _))) in
            filtered.zip(plain)
        {
            let cpu = shot(&mut software, a, size);
            let wgpu = shot(&mut gpu, b, size);
            let unfiltered = shot(&mut gpu, plain, size);
            let unfiltered_cpu = shot(&mut software, plain_cpu, size);
            let effect = worst(&wgpu, &unfiltered).min(worst(&cpu, &unfiltered_cpu));
            println!("gpu: {name}: the filter moves {effect}");
            assert!(effect >= 20, "{name}: drawn unfiltered? ({effect})");
        }
    }

    /// The scene whose filtered picture is composited MINIFIED (resampled
    /// from a reduced level), not copied: its pictures are no stored texels.
    /// It is checked against its own model instead ([`minified_wrong`]).
    const MINIFIED: &str = "minified shadow";

    /// The minified scene's layer drawn unminified: its filtered picture
    /// composited one texel per pixel (an identity composite), in a window
    /// holding all of it.
    fn minified_twin() -> El<'static> {
        container(
            layer(shape().width(61.0).height(61.0).fill(rgb8(200, 100, 50)))
                .filter_quality(FilterQuality::Bilinear)
                .filter(FilterList::new(vec![Filter::DropShadow(
                    DropShadow::new(Vector::new(9.0, 6.0), Color::BLACK).with_blur(Length::px(2.0)),
                )])),
        )
        .padding(10.0)
        .into()
    }

    const TWIN: Size = Size::new(100.0, 100.0);

    /// The minified scene's filtered picture as the software backend stores
    /// it, `(P, A)` per texel, from its unminified twin's pictures over
    /// black (`P`) and white (`P + 255 − A`), validated as stored texels; and
    /// where it lies (layout units, whole pixels).
    fn minified_filtered(software: &mut Renderer) -> Result<(Vec<[u8; 4]>, [u32; 2]), String> {
        let white = shot(software, minified_twin(), TWIN);
        let black = shot_over(software, minified_twin(), TWIN, Color::BLACK);
        let texels = white
            .chunks(4)
            .zip(black.chunks(4))
            .enumerate()
            .map(|(pixel, (w, b))| {
                let alpha = 255 - (i32::from(w[0]) - i32::from(b[0]));
                let ok = (0..3).all(|c| {
                    255 - (i32::from(w[c]) - i32::from(b[c])) == alpha && i32::from(b[c]) <= alpha
                }) && (0..=255).contains(&alpha);
                ok.then(|| [b[0], b[1], b[2], u8::try_from(alpha).unwrap()])
                    .ok_or_else(|| format!("twin pixel {pixel}: {w:?} / {b:?} is no stored texel"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok((texels, [TWIN.width as u32, TWIN.height as u32]))
    }

    /// The minified scene on `renderer`, stage by stage against independent
    /// `f64` models in the backend's own space (D62), each stage from what
    /// the stage before STORED, each store either way (`space::stored`):
    /// - the filtered picture: the software backend's stored texels
    ///   (`filtered`, from the unminified twin), on wgpu carried into its
    ///   storage (`filter_store_into_cache`, D64, as the other scenes show);
    /// - its reduced level, read back: every texel a store of the 2×2
    ///   halving of those texels in linear light (`reduce`, `reduce.rs`'s
    ///   contract), the level as large as the halving makes it;
    /// - the picture: that level read where each pixel's centre maps through
    ///   the inverse of the layer's `scale(0.35)` about its centre (40.5, 40.5),
    ///   bilinearly, its quad ramping one device pixel at the level's edges,
    ///   over white (`space::resample`).
    ///
    /// Returns what does not hold.
    fn minified_wrong(
        renderer: &mut Renderer,
        scene: El<'static>,
        size: Size,
        filtered: &(Vec<[u8; 4]>, [u32; 2]),
    ) -> Vec<String> {
        use iced_texture_cache::testing;
        use space::resample::{Composite, Kernel, Texture, around, invert, scale};
        let space = space::Space::of(renderer);
        let mut read = None;
        let white = shot_over_then(renderer, scene, size, Color::WHITE, |renderer| {
            read = testing::last_filtered_reduction()
                .map(|note| (note, testing::texture_bytes(renderer, note.reduced)));
        });
        let Some((note, Some((rsize, rtexels)))) = read else {
            return vec![format!(
                "the minified picture was not drawn reduced, or its level not read back: {:?}",
                read.map(|(note, r)| (note, r.is_some()))
            )];
        };
        if note.level != 1 || note.scale != 1.0 {
            return vec![format!("the model covers one halving at scale 1: {note:?}")];
        }
        let (bx, by) = (note.bounds.x, note.bounds.y);
        if bx.fract() != 0.0 || by.fract() != 0.0 || bx < 0.0 || by < 0.0 {
            return vec![format!(
                "the filtered picture lies off whole pixels: {note:?}"
            )];
        }
        let (bx, by) = (bx as u32, by as u32);
        let (fw, fh) = (note.bounds.width as u32, note.bounds.height as u32);
        if rsize.width != fw.div_ceil(2) || rsize.height != fh.div_ceil(2) {
            return vec![format!("level {rsize:?} for a {fw}×{fh} picture")];
        }
        let mut wrong = Vec::new();
        let (twin, [tw, th]) = filtered;
        // The filtered texel (x, y): the twin's pixel there, as this backend
        // stores it; past the picture transparent.
        let texel = |x: u32, y: u32| -> [u8; 4] {
            if x >= fw || y >= fh || bx + x >= *tw || by + y >= *th {
                return [0; 4];
            }
            let stored = twin[((by + y) * tw + bx + x) as usize];
            match space {
                space::Space::Encoded => stored,
                space::Space::Linear => {
                    testing::filter_store_into_cache(stored.map(|value| f32::from(value) / 255.0))
                }
            }
        };
        let mut level = Texture::new(rsize.width as usize, rsize.height as usize);
        for y in 0..rsize.height {
            for x in 0..rsize.width {
                let at = ((y * rsize.width + x) * 4) as usize;
                let got = [
                    rtexels[at],
                    rtexels[at + 1],
                    rtexels[at + 2],
                    rtexels[at + 3],
                ];
                let quad = [
                    texel(2 * x, 2 * y),
                    texel(2 * x + 1, 2 * y),
                    texel(2 * x, 2 * y + 1),
                    texel(2 * x + 1, 2 * y + 1),
                ];
                if let Err(why) = reduce::halving_holds(space, quad, got) {
                    wrong.push(format!("reduced texel ({x}, {y}): {why}"));
                }
                level.texels[(y * rsize.width + x) as usize] = got;
            }
        }
        let units = |texels: u32| f64::from(texels) * 2.0 / f64::from(note.scale);
        let composite = Composite {
            to_local: invert(around(scale(0.35, 0.35), 40.5, 40.5)),
            bounds: [
                f64::from(note.bounds.x),
                f64::from(note.bounds.y),
                units(rsize.width),
                units(rsize.height),
            ],
            texture: level,
            kernel: Kernel::Bilinear,
            corners: None,
        };
        let (bad, first) = space::resample::check(
            &white,
            size.width as u32,
            space,
            |x, y| composite.at(space, x, y),
            4,
        );
        if bad > 0 {
            wrong.push(format!("{bad} px off the composite: {}", first.join("; ")));
        }
        wrong
    }

    /// Per backend (D62, D64): every scene's filtered texels, recovered
    /// exactly from the software backend's pictures over black (`P`) and
    /// over white (`P + 255 − A`, an identity composite), are the software
    /// backend's own store; wgpu stores the same working values carried
    /// into its storage (`filter_store_into_cache`, D64), composited in
    /// linear light: over black exactly that byte, over white a store of
    /// `encode(decode(b) + 1 − α)` (`space`). Opaque sources make both
    /// backends' working values the same bytes.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn each_backend_filters_against_its_own_reference() {
        use iced_texture_cache::testing::filter_store_into_cache;
        let mut software = headless_tiny_skia();
        let mut gpu = headless_wgpu();
        let mut wrong = Vec::new();
        let all = scenes(true)
            .into_iter()
            .zip(scenes(true))
            .zip(scenes(true).into_iter().zip(scenes(true)));
        for (((name, first, size), (_, second, _)), ((_, third, _), (_, fourth, _))) in all {
            if name == MINIFIED {
                let filtered = match minified_filtered(&mut software) {
                    Ok(filtered) => filtered,
                    Err(why) => {
                        wrong.push(format!("{name}: {why}"));
                        continue;
                    }
                };
                for (backend, renderer, scene) in [
                    ("software", &mut software, first),
                    ("wgpu", &mut gpu, third),
                ] {
                    let bad = minified_wrong(renderer, scene, size, &filtered);
                    println!(
                        "{backend}: {name}: {} wrong{}",
                        bad.len(),
                        bad.first()
                            .map_or(String::new(), |f| format!(", first {f}"))
                    );
                    if !bad.is_empty() {
                        wrong.push(format!("{backend}: {name}: {} ({})", bad.len(), bad[0]));
                    }
                }
                continue;
            }
            let cpu_white = shot(&mut software, first, size);
            let cpu_black = shot_over(&mut software, second, size, Color::BLACK);
            let gpu_white = shot(&mut gpu, third, size);
            let gpu_black = shot_over(&mut gpu, fourth, size, Color::BLACK);
            let width = size.width as usize;
            let (mut checked, mut translucent, mut bad) = (0_usize, 0_usize, Vec::new());
            for (pixel, ((cw, cb), (gw, gb))) in cpu_white
                .chunks(4)
                .zip(cpu_black.chunks(4))
                .zip(gpu_white.chunks(4).zip(gpu_black.chunks(4)))
                .enumerate()
            {
                let at = (pixel % width, pixel / width);
                // The software backend's stored texel: P over black, and
                // A from P + 255 − A over white, alike in every channel.
                let alphas: Vec<i32> = (0..3)
                    .map(|channel| 255 - (i32::from(cw[channel]) - i32::from(cb[channel])))
                    .collect();
                let alpha = alphas[0];
                if alphas.iter().any(|&other| other != alpha)
                    || !(0..=255).contains(&alpha)
                    || (0..3).any(|channel| i32::from(cb[channel]) > alpha)
                {
                    bad.push(format!(
                        "{at:?}: software {cw:?} / {cb:?} is no stored texel"
                    ));
                    continue;
                }
                let alpha = alpha as u8;
                checked += 1;
                if alpha > 0 && alpha < 255 {
                    translucent += 1;
                }
                let working = [cb[0], cb[1], cb[2], alpha].map(|v| f32::from(v) / 255.0);
                let stored = filter_store_into_cache(working);
                let coverage = f64::from(alpha) / 255.0;
                for channel in 0..3 {
                    let linear = space::decode(f64::from(stored[channel]) / 255.0);
                    let white = space::encode(linear + 1.0 - coverage) * 255.0;
                    if gb[channel] != stored[channel] || !space::holds(gw[channel], white) {
                        bad.push(format!(
                            "{at:?} channel {channel}: wgpu {gw:?} / {gb:?}, want {white:.3} / {} \
                             (software texel {:?} at {alpha})",
                            stored[channel],
                            &cb[..3]
                        ));
                        break;
                    }
                }
            }
            println!(
                "gpu: {name}: {checked} texels, {translucent} translucent, {} wrong{}",
                bad.len(),
                bad.first()
                    .map_or(String::new(), |first| format!(", first {first}"))
            );
            if !bad.is_empty() {
                wrong.push(format!("{name}: {} ({})", bad.len(), bad[0]));
            }
        }
        assert!(wrong.is_empty(), "{wrong:?}");
    }
}

/// Public Frosted selects the prior completed raw source, before the source's
/// own CSS effects. Its first frame has no publication and preserves the
/// destination. The same twelve member, scroll, group, minified, tiled and 3D
/// scenes also run through the explicit live legacy protocol below.
/// Ordinary source-only paints independently establish opaque raw interiors
/// and the filtered destination beneath transparent source regions.
#[test]
fn glass_over_a_filtered_layer_reads_the_previous_raw_picture() {
    assert_filtered_source_contracts(headless_tiny_skia, ReaderPath::Snapshot);
}

#[test]
fn legacy_glass_reads_the_live_filtered_picture_from_the_first_frame() {
    assert_filtered_source_contracts(headless_tiny_skia, ReaderPath::Legacy);
}

#[allow(clippy::too_many_lines)] // one scene, every way of drawing its layer
fn assert_filtered_source_contracts(new_renderer: fn() -> Renderer, path: ReaderPath) {
    use iced_texture_cache::transform::TransformOrigin;
    use iced_texture_cache::transform::scene::TransformStyle;
    use iced_texture_cache::{TextureCache, cached, scrollable};

    #[derive(Clone, Copy, Default)]
    struct Case {
        name: &'static str,
        /// A member overflowing the layer's box.
        members: bool,
        /// The layer's content in a scrollable its size.
        clip: bool,
        /// The layer inside a group at opacity 0.6.
        group: bool,
        /// The layer drawn at half scale (its texture at full scale).
        minified: bool,
        /// Tiles forced, the layer wider than one tile.
        tiled: bool,
        /// The layer a plane of its parent's 3D context.
        plane: bool,
        /// A drop shadow rather than invert.
        shadow: bool,
    }
    const SIZE: Size = Size::new(160.0, 110.0);
    let at = |content: El<'static>, x: f32, y: f32| -> El<'static> {
        container(content)
            .padding(iced::Padding {
                top: y,
                left: x,
                right: 0.0,
                bottom: 0.0,
            })
            .into()
    };
    let block = |w: f32, h: f32, color: Color| -> El<'static> {
        shape().width(w).height(h).fill(color).into()
    };
    let base = Case::default();
    let cases = [
        Case {
            name: "memberless",
            ..base
        },
        Case {
            name: "members",
            members: true,
            ..base
        },
        Case {
            name: "scroll and shadow",
            members: true,
            clip: true,
            shadow: true,
            ..base
        },
        Case {
            name: "members and shadow",
            members: true,
            shadow: true,
            ..base
        },
        Case {
            name: "in a group",
            members: true,
            group: true,
            shadow: true,
            ..base
        },
        Case {
            name: "memberless in a group",
            group: true,
            ..base
        },
        Case {
            name: "minified",
            members: true,
            minified: true,
            shadow: true,
            ..base
        },
        Case {
            name: "memberless minified",
            minified: true,
            ..base
        },
        Case {
            name: "tiled",
            tiled: true,
            ..base
        },
        Case {
            name: "tiled with members",
            tiled: true,
            members: true,
            shadow: true,
            ..base
        },
        Case {
            name: "a plane",
            plane: true,
            members: true,
            shadow: true,
            ..base
        },
        Case {
            name: "a memberless plane",
            plane: true,
            ..base
        },
    ];
    let _runs = CompositionRuns::select(path);
    for case in cases {
        // Interior points: the source's own plane; then the member (invert)
        // or the shadow below the plane, clear of the member's.
        let points: &[(u32, u32)] = match (case.members, case.shadow) {
            (_, true) => &[(30, 22), (20, 62)],
            (true, false) => &[(30, 22), (54, 62)],
            (false, false) => &[(30, 22), (60, 22)],
        };
        let scene =
            |source: &TextureCache, glass: bool, group: bool, own_filter: bool| -> El<'static> {
                // Laid out at `k` times the size, drawn at 1/k when minified.
                let k = if case.minified { 2.0 } else { 1.0 };
                // A red plane, 70×30 on screen (much wider in tiles); a blue
                // member 30×30 below it, overflowing.
                let width = if case.tiled { 1400.0 } else { 70.0 };
                let mut content: Vec<El<'static>> =
                    vec![block(width * k, 30.0 * k, Color::from_rgb(0.9, 0.1, 0.1))];
                if case.members {
                    content.push(
                        layer(block(30.0 * k, 30.0 * k, Color::from_rgb(0.1, 0.2, 0.9)))
                            .translate(Vector::new(30.0 * k, 32.0 * k))
                            .into(),
                    );
                }
                let inner: El<'static> = iced_texture_cache::stack(content).into();
                let inner: El<'static> = if case.clip {
                    scrollable(inner)
                        .direction(scrollable::Direction::Vertical(
                            scrollable::Scrollbar::hidden(),
                        ))
                        .width(70.0)
                        .height(30.0)
                        .into()
                } else {
                    inner
                };
                let filter = if case.shadow {
                    FilterList::new([Filter::DropShadow(DropShadow::new(
                        Vector::new(0.0, 30.0 * k),
                        Color::from_rgb(0.1, 0.2, 0.9),
                    ))])
                } else {
                    FilterList::new([Filter::Invert(1.0)])
                };
                let mut filtered = cached(source.clone(), inner).filter(if own_filter {
                    filter
                } else {
                    FilterList::none()
                });
                if case.minified {
                    filtered = filtered
                        .scale(0.5)
                        .transform_origin(TransformOrigin::TOP_LEFT);
                }
                let source_layer = at(filtered.into(), 10.0, 10.0);
                // In tiles: laid out its full width in a horizontal scrollable
                // (the window would otherwise limit it).
                let source_layer: El<'static> = if case.tiled {
                    scrollable(source_layer)
                        .direction(scrollable::Direction::Horizontal(
                            scrollable::Scrollbar::hidden(),
                        ))
                        .width(SIZE.width)
                        .height(SIZE.height)
                        .into()
                } else {
                    source_layer
                };
                let source_layer: El<'static> = if case.plane {
                    layer(iced_texture_cache::stack([source_layer]))
                        .transform_style(TransformStyle::Preserve3d)
                        .into()
                } else {
                    source_layer
                };
                let source_layer: El<'static> = if group {
                    layer(iced_texture_cache::stack([source_layer]))
                        .opacity(0.6)
                        .into()
                } else {
                    source_layer
                };
                let mut layers = vec![block(SIZE.width, SIZE.height, Color::WHITE), source_layer];
                if glass {
                    layers.push(at(
                        filter_reader(source, Size::new(100.0, 80.0), path),
                        5.0,
                        5.0,
                    ));
                }
                iced_texture_cache::stack(layers).into()
            };
        iced_texture_cache::testing::force_tiles(case.tiled);
        // What the layer alone paints (the group's opacity is the group's,
        // not the layer's picture).
        let painted = {
            let mut renderer = new_renderer();
            shot(
                &mut renderer,
                scene(&TextureCache::new(), false, false, true),
                SIZE,
            )
        };
        // Independent ordinary paints establish the missing-source target
        // and the raw source material, without either glass evaluator.
        let destination = shot(
            &mut new_renderer(),
            scene(&TextureCache::new(), false, case.group, true),
            SIZE,
        );
        let raw = shot(
            &mut new_renderer(),
            scene(&TextureCache::new(), false, false, false),
            SIZE,
        );
        // Glass over it, frame after frame in one window.
        let source = TextureCache::new();
        let mut renderer = new_renderer();
        let mut cache = user_interface::Cache::default();
        let mut frames = Vec::new();
        let mut now = Instant::now();
        let mut blurs = Vec::new();
        let before = reader_filter_runs(&renderer, path);
        for _ in 0..4 {
            now += Duration::from_millis(16);
            let mut ui: UserInterface<'_, (), iced::Theme, Renderer> = UserInterface::build(
                scene(&source, true, case.group, true),
                SIZE,
                cache,
                &mut renderer,
            );
            let _ = ui.update(
                &[Event::Window(window::Event::RedrawRequested(now))],
                mouse::Cursor::Unavailable,
                &mut renderer,
                &mut clipboard::Null,
                &mut Vec::new(),
            );
            renderer.reset(Rectangle::with_size(SIZE));
            ui.draw(
                &mut renderer,
                &iced::Theme::Light,
                &renderer::Style {
                    text_color: Color::BLACK,
                },
                mouse::Cursor::Unavailable,
            );
            cache = ui.into_cache();
            frames.push(renderer.screenshot(
                Size::new(SIZE.width as u32, SIZE.height as u32),
                1.0,
                Color::WHITE,
            ));
            blurs.push(reader_filter_runs(&renderer, path) - before);
        }
        iced_texture_cache::testing::force_tiles(false);
        let name = case.name;
        if path == ReaderPath::Snapshot {
            assert_eq!(
                frames[0], destination,
                "{name}: missing source preserves the complete destination"
            );
            assert_eq!(blurs, [0, 1, 1, 1], "{name}: cumulative canonical F work");
        }
        for (index, frame) in frames.iter().enumerate() {
            for (probe, &(x, y)) in points.iter().enumerate() {
                let reference = match path {
                    ReaderPath::Legacy => &painted,
                    ReaderPath::Snapshot if index == 0 || (case.shadow && probe == 1) => {
                        &destination
                    }
                    ReaderPath::Snapshot => &raw,
                };
                let (got, want) = (
                    pixel(frame, SIZE.width as u32, x, y),
                    pixel(reference, SIZE.width as u32, x, y),
                );
                if path == ReaderPath::Snapshot {
                    assert_eq!(
                        got, want,
                        "{name}, frame {index}, ({x}, {y}): completed raw source or transparent-source destination"
                    );
                } else {
                    for c in 0..3 {
                        assert!(
                            got[c].abs_diff(want[c]) <= 1,
                            "{name}, frame {index}, ({x}, {y}): legacy pane {got:?}, painted source {want:?}"
                        );
                    }
                }
            }
        }
        let settled = if path == ReaderPath::Snapshot {
            &frames[1..]
        } else {
            &frames[..]
        };
        assert!(
            settled.windows(2).all(|pair| pair[0] == pair[1]),
            "{name}: settled pane picture changed between identical frames"
        );
        // At rest, the pane's read is not filtered again (seed 2: the
        // pane's input alternated between pictures, each re-blurred).
        assert_eq!(
            blurs[1], blurs[3],
            "{name}: glass blurred again at rest ({blurs:?})"
        );
    }
}

/// A filtered layer whose picture is its group surface (a member
/// overflowing it), in one window frame after frame (takeover 5, the open
/// thread of takeover 4):
/// - at rest the surface is recorded once and the filter run once: the
///   filtered texture is reused, so nothing reads the surface and it is
///   freed (evictable) — and it must not then be recorded again for
///   nothing (it was, every other frame: freed after a frame unread, then
///   recorded by `build_surface` although the filter's output was current);
/// - when only the filter changes, only the member's colour, only the
///   layer's own colour, or only the member's place — the surface's content
///   changing under the same cache, or the surface freed and needed again
///   — the retained window draws what a fresh one does, byte for byte.
#[allow(clippy::too_many_lines)] // the scene, its states, then each frame's checks
fn assert_a_filtered_group_records_once_and_follows_changes(new_renderer: fn() -> Renderer) {
    #[derive(Clone, Copy, PartialEq, Debug)]
    struct State {
        amount: f32,
        own: Color,
        member: Color,
        offset: f32,
    }
    use iced_texture_cache::{TextureCache, cached};
    const SIZE: Size = Size::new(120.0, 100.0);
    // A paint change is told as an app tells it: `invalidate` on the
    // layer's cache (`auto_invalidate` sees events, not new colours).
    let scene = |state: State, own: &TextureCache, member: &TextureCache| -> El<'static> {
        let block = |w: f32, h: f32, color: Color| -> El<'static> {
            shape().width(w).height(h).fill(color).into()
        };
        let content: Vec<El<'static>> = vec![
            block(60.0, 30.0, state.own),
            cached(member.clone(), block(30.0, 30.0, state.member))
                .translate(Vector::new(state.offset, 32.0))
                .into(),
        ];
        let filtered = cached(own.clone(), stack(content))
            .filter(FilterList::new([Filter::Invert(state.amount)]));
        stack([
            block(SIZE.width, SIZE.height, Color::WHITE),
            container(filtered)
                .padding(iced::Padding {
                    top: 10.0,
                    left: 10.0,
                    right: 0.0,
                    bottom: 0.0,
                })
                .into(),
        ])
        .into()
    };
    let rest = State {
        amount: 1.0,
        own: Color::from_rgb(0.9, 0.1, 0.1),
        member: Color::from_rgb(0.1, 0.2, 0.9),
        offset: 30.0,
    };
    let states = [
        rest,
        State {
            amount: 0.6,
            ..rest
        },
        State {
            member: Color::from_rgb(0.2, 0.8, 0.3),
            ..rest
        },
        State {
            own: Color::from_rgb(0.3, 0.3, 0.8),
            ..rest
        },
        State {
            offset: 41.0,
            ..rest
        },
    ];
    let mut renderer = new_renderer();
    let mut cache = user_interface::Cache::default();
    let mut now = Instant::now();
    let mut failures = Vec::new();
    let (own, member) = (TextureCache::new(), TextureCache::new());
    let mut previous = rest;
    for state in states {
        if state.own != previous.own {
            own.invalidate();
        }
        if state.member != previous.member {
            member.invalidate();
        }
        previous = state;
        let fresh = shot(
            &mut new_renderer(),
            scene(state, &TextureCache::new(), &TextureCache::new()),
            SIZE,
        );
        let mut records = Vec::new();
        let before = iced_texture_cache::testing::group_surface_records();
        // Eight frames of each state: the first changes it, the rest are at
        // rest.
        for frame in 0..8 {
            now += Duration::from_millis(16);
            let mut ui: UserInterface<'_, (), iced::Theme, Renderer> =
                UserInterface::build(scene(state, &own, &member), SIZE, cache, &mut renderer);
            let _ = ui.update(
                &[Event::Window(window::Event::RedrawRequested(now))],
                mouse::Cursor::Unavailable,
                &mut renderer,
                &mut clipboard::Null,
                &mut Vec::new(),
            );
            renderer.reset(Rectangle::with_size(SIZE));
            ui.draw(
                &mut renderer,
                &iced::Theme::Light,
                &renderer::Style {
                    text_color: Color::BLACK,
                },
                mouse::Cursor::Unavailable,
            );
            cache = ui.into_cache();
            let retained = renderer.screenshot(
                Size::new(SIZE.width as u32, SIZE.height as u32),
                1.0,
                Color::WHITE,
            );
            if retained != fresh {
                let differ = retained.iter().zip(&fresh).filter(|(a, b)| a != b).count();
                failures.push(format!(
                    "{state:?}, frame {frame}: {differ} bytes differ from fresh"
                ));
            }
            records.push(iced_texture_cache::testing::group_surface_records());
        }
        // The changed frame records the surface at most once; from the
        // second frame on, at rest, nothing.
        if records[0] - before > 1 {
            failures.push(format!(
                "{state:?}: the group surface recorded {} times in one frame",
                records[0] - before
            ));
        }
        if records[1] != records[7] {
            failures.push(format!(
                "{state:?}: the group surface recorded again at rest (cumulative {records:?})"
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// D88: a filtered layer drawn minified keeps its REDUCED level, not its
/// full-resolution filtered texture, and never runs its filter again only
/// because that texture was let go. In one window, frame after frame:
/// - unchanged minified frames run the filter no more (it ran every other
///   frame: the filtered texture, unused while only its level was drawn,
///   was freed and made again), and the full-resolution texture is let go
///   while the reduced one stays;
/// - a filter change or a content change runs it once, and the window
///   draws what a fresh one does;
/// - canonical glass reads the native raw publication, without requiring the
///   full CSS-filtered texture; the separate direct legacy matrix retains its
///   original live filtered-source allocation checks;
/// - another level, magnifying and minifying back each draw what a fresh
///   window does, running the filter once at the change when the
///   full-resolution texture was let go, none when it is held (a transform
///   change alone does not re-stamp the filter: D102), and none after;
/// - the layer removed, its textures go.
#[allow(clippy::too_many_lines)] // the scene, its phases, then each frame's checks
fn assert_a_minified_filtered_layer_keeps_only_its_reduced_level(
    new_renderer: fn() -> Renderer,
    path: ReaderPath,
) {
    use iced_texture_cache::{TextureCache, cached, testing};
    #[derive(Clone, Copy, PartialEq, Debug)]
    struct State {
        scale: f32,
        shadow: Color,
        colour: Color,
        glass: bool,
        present: bool,
    }
    const SIZE: Size = Size::new(120.0, 120.0);
    const FRAMES: usize = 7;
    let _runs = CompositionRuns::select(path);
    // The pane is always there, so glass coming and going changes nothing
    // else in the scene: without glass it reads `idle`, a cache nothing
    // draws (and so shows nothing).
    let scene = |state: State, own: &TextureCache, idle: &TextureCache| -> El<'static> {
        let mut layers: Vec<El<'static>> = vec![
            shape()
                .width(SIZE.width)
                .height(SIZE.height)
                .fill(Color::WHITE)
                .into(),
        ];
        if state.present {
            let filtered = cached(
                own.clone(),
                shape().width(61.0).height(61.0).fill(state.colour),
            )
            .filter_quality(FilterQuality::Bilinear)
            .filter(FilterList::new([Filter::DropShadow(
                DropShadow::new(Vector::new(6.0, 6.0), state.shadow).with_blur(Length::px(3.0)),
            )]))
            .scale(state.scale);
            layers.push(
                container(filtered)
                    .padding(iced::Padding {
                        top: 20.0,
                        left: 20.0,
                        right: 0.0,
                        bottom: 0.0,
                    })
                    .into(),
            );
        }
        let read = if state.glass { own } else { idle };
        layers.push(
            container(filter_reader(read, Size::new(50.0, 40.0), path))
                .padding(iced::Padding {
                    top: 35.0,
                    left: 35.0,
                    right: 0.0,
                    bottom: 0.0,
                })
                .into(),
        );
        stack(layers).into()
    };
    let rest = State {
        scale: 0.35,
        shadow: Color::from_rgba(0.0, 0.0, 0.3, 0.8),
        colour: Color::from_rgb(0.9, 0.5, 0.1),
        glass: false,
        present: true,
    };
    let filter_changed = State {
        shadow: Color::from_rgba(0.3, 0.0, 0.0, 0.8),
        ..rest
    };
    let changed = State {
        colour: Color::from_rgb(0.1, 0.6, 0.3),
        ..filter_changed
    };
    // Each phase: its state, the most filter runs its first frame may
    // take, and whether the full-resolution texture must be held (`Some`)
    // or let go (`Some(false)`) by its last frame. From "glass" on, only
    // what the phase names changes.
    let phases: [(&str, State, u64, Option<bool>); 9] = [
        ("minified", rest, 1, Some(false)),
        ("filter changed", filter_changed, 1, Some(false)),
        ("content changed", changed, 1, Some(false)),
        // Only direct legacy glass needs the live filtered picture again.
        // D19 reads native raw source, leaving the CSS reduction sufficient.
        (
            "glass",
            State {
                glass: true,
                ..changed
            },
            u64::from(path == ReaderPath::Legacy),
            Some(path == ReaderPath::Legacy),
        ),
        ("glass gone", changed, 0, Some(false)),
        (
            "another level",
            State {
                scale: 0.2,
                ..changed
            },
            1,
            Some(false),
        ),
        (
            "magnified",
            State {
                scale: 1.0,
                ..changed
            },
            1,
            Some(true),
        ),
        // No run: the full-resolution texture is held from the magnified
        // phase, and a change of transform alone leaves the filter's stamp
        // as it was (D102; one run before).
        ("minified again", changed, 0, Some(false)),
        (
            "removed",
            State {
                present: false,
                ..changed
            },
            0,
            None,
        ),
    ];
    let mut renderer = new_renderer();
    let mut cache = user_interface::Cache::default();
    let mut now = Instant::now();
    let mut failures = Vec::new();
    let (own, idle) = (TextureCache::new(), TextureCache::new());
    let mut previous = rest;
    let mut last_reduction = None;
    for (name, state, first_runs, held) in phases {
        if state.colour != previous.colour {
            own.invalidate();
        }
        previous = state;
        let fresh = shot(
            &mut new_renderer(),
            scene(state, &TextureCache::new(), &TextureCache::new()),
            SIZE,
        );
        // The premise of the glass phase: the pane shows the layer (what it
        // shows differs from the same scene without glass).
        if state.glass {
            let without = shot(
                &mut new_renderer(),
                scene(
                    State {
                        glass: false,
                        ..state
                    },
                    &TextureCache::new(),
                    &TextureCache::new(),
                ),
                SIZE,
            );
            let shown = fresh.iter().zip(&without).filter(|(a, b)| a != b).count();
            println!("{name}: the pane changes {shown} bytes");
            if shown == 0 {
                failures.push(format!("{name}: the pane shows nothing of the layer"));
            }
        }
        let mut runs = Vec::new();
        let mut holds = Vec::new();
        let mut named_runs = Vec::new();
        for frame in 0..FRAMES {
            now += Duration::from_millis(16);
            let before = testing::filter_runs();
            let named_before = reader_filter_runs(&renderer, path);
            let mut ui: UserInterface<'_, (), iced::Theme, Renderer> =
                UserInterface::build(scene(state, &own, &idle), SIZE, cache, &mut renderer);
            let _ = ui.update(
                &[Event::Window(window::Event::RedrawRequested(now))],
                mouse::Cursor::Unavailable,
                &mut renderer,
                &mut clipboard::Null,
                &mut Vec::new(),
            );
            renderer.reset(Rectangle::with_size(SIZE));
            ui.draw(
                &mut renderer,
                &iced::Theme::Light,
                &renderer::Style {
                    text_color: Color::BLACK,
                },
                mouse::Cursor::Unavailable,
            );
            cache = ui.into_cache();
            let retained = renderer.screenshot(
                Size::new(SIZE.width as u32, SIZE.height as u32),
                1.0,
                Color::WHITE,
            );
            runs.push(testing::filter_runs() - before);
            named_runs.push(reader_filter_runs(&renderer, path) - named_before);
            if state.present && state.scale < 1.0 {
                last_reduction = testing::last_filtered_reduction();
            }
            holds.push(last_reduction.map(|note| {
                (
                    testing::holds_texture(&renderer, note.filtered),
                    testing::holds_texture(&renderer, note.reduced),
                )
            }));
            if retained != fresh {
                let differ = retained.iter().zip(&fresh).filter(|(a, b)| a != b).count();
                failures.push(format!(
                    "{name}, frame {frame}: {differ} bytes differ from a fresh window"
                ));
            }
        }
        println!("{name}: filter runs per frame {runs:?}, (filtered, reduced) held {holds:?}");
        if runs[0] > first_runs {
            failures.push(format!(
                "{name}: {} filter runs at the change, at most {first_runs}",
                runs[0]
            ));
        }
        if runs[1..].iter().any(|runs| *runs != 0) {
            failures.push(format!(
                "{name}: the filter ran again on unchanged frames ({runs:?})"
            ));
        }
        if path == ReaderPath::Snapshot && state.glass {
            assert_eq!(
                named_runs,
                [1, 0, 0, 0, 0, 0, 0],
                "one canonical F then settled reuse"
            );
            assert_native_matches_raw_source(&mut renderer, &own, new_renderer, state.colour);
        }
        let last = holds[FRAMES - 1];

        match (held, last) {
            (Some(held), Some((filtered, reduced))) => {
                if filtered != held {
                    failures.push(format!(
                        "{name}: the full-resolution filtered texture is {} by the last frame",
                        if filtered { "held" } else { "not held" }
                    ));
                }
                // The reduced level is kept while it is drawn (the
                // magnified phase draws none: it may go).
                if state.scale < 1.0 && !reduced {
                    failures.push(format!("{name}: the reduced level is not held"));
                }
            }
            (None, Some((filtered, reduced))) => {
                if filtered || reduced {
                    failures.push(format!(
                        "{name}: textures of the removed layer still held (filtered \
                         {filtered}, reduced {reduced})"
                    ));
                }
            }
            (_, None) => failures.push(format!("{name}: never drawn reduced")),
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn a_minified_filtered_layer_keeps_only_its_reduced_level() {
    assert_a_minified_filtered_layer_keeps_only_its_reduced_level(
        headless_tiny_skia,
        ReaderPath::Snapshot,
    );
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "needs a GPU adapter"]
fn gpu_a_minified_filtered_layer_keeps_only_its_reduced_level() {
    assert_a_minified_filtered_layer_keeps_only_its_reduced_level(
        minified_gpu_renderer,
        ReaderPath::Snapshot,
    );
}

#[test]
fn legacy_minified_filtered_layer_keeps_its_live_reader_input() {
    assert_a_minified_filtered_layer_keeps_only_its_reduced_level(
        headless_tiny_skia,
        ReaderPath::Legacy,
    );
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "needs a GPU adapter"]
fn gpu_legacy_minified_filtered_layer_keeps_its_live_reader_input() {
    assert_a_minified_filtered_layer_keeps_only_its_reduced_level(
        minified_gpu_renderer,
        ReaderPath::Legacy,
    );
}

#[cfg(feature = "wgpu")]
fn minified_gpu_renderer() -> Renderer {
    iced_texture_cache::testing::gpu_permit::weighted(&[], 160, || {
        iced_test::futures::futures::executor::block_on(<Renderer as Headless>::new(
            iced::Font::DEFAULT,
            iced::Pixels(16.0),
            Some("wgpu"),
        ))
    })
    .expect("a GPU adapter is available")
}

/// The publication must own the complete raw source, independently of the
/// separate CSS-filtered full-resolution allocation and reduced output.
fn assert_native_matches_raw_source(
    renderer: &mut Renderer,
    source: &iced_texture_cache::TextureCache,
    new_renderer: fn() -> Renderer,
    colour: Color,
) {
    use iced_texture_cache::{TextureCache, cached, testing};

    let reference = TextureCache::new();
    let mut raw = None;
    // An ordinary independent paint establishes the raw native source. It
    // neither requires the tested source's reclaimable backing nor reads glass.
    let _ = shot_over_then(
        &mut new_renderer(),
        cached(
            reference.clone(),
            shape().width(61.0).height(61.0).fill(colour),
        )
        .into(),
        Size::new(120.0, 120.0),
        Color::WHITE,
        |renderer| raw = testing::texture_bytes(renderer, reference.id()),
    );
    let raw = raw.expect("independent ordinary raw source pixels");
    let held = testing::hold_snapshot_version(renderer, source)
        .expect("canonical reader owns a native source");
    let native = testing::held_snapshot_level_bytes(renderer, &held, 0)
        .expect("complete native source bytes");
    assert_eq!(
        native, raw,
        "D19 source precedes its own CSS drop shadow and minification"
    );
}

/// D102: a filter's stamp is what its output depends on — the source's
/// content (a layer's own, a group's members and where each lies in it),
/// the filter and the texture's grid — not where or how the layer itself is
/// composited. A filtered layer alone and a filtered group are moved,
/// rotated and faded frame after frame, unminified: the filter runs on
/// their first frame and never again, and every frame draws what a fresh
/// window does. Then a member moving inside the group, and the layer's own
/// content changing, each run it once (its output changed).
#[allow(clippy::too_many_lines)] // the scene, its phases, then each frame's checks
fn assert_a_transform_change_does_not_run_the_filter_again(new_renderer: fn() -> Renderer) {
    use iced_texture_cache::transform::TransformList;
    use iced_texture_cache::{TextureCache, cached, testing};
    #[derive(Clone, Copy, PartialEq, Debug)]
    struct State {
        at: Vector,
        turn: f32,
        opacity: f32,
        member: f32,
        colour: Color,
    }
    const SIZE: Size = Size::new(160.0, 120.0);
    let scene = |state: State, caches: &[TextureCache; 3]| -> El<'static> {
        let block = |w: f32, h: f32, color: Color| -> El<'static> {
            shape().width(w).height(h).fill(color).into()
        };
        let shadow = FilterList::new([Filter::DropShadow(
            DropShadow::new(Vector::new(4.0, 3.0), Color::from_rgba(0.0, 0.0, 0.3, 0.8))
                .with_blur(Length::px(2.0)),
        )]);
        let pose = |state: State| {
            TransformList::new()
                .translate(state.at.x, state.at.y)
                .rotate(iced::Radians(state.turn))
        };
        let alone = cached(caches[0].clone(), block(30.0, 24.0, state.colour))
            .filter_quality(FilterQuality::Bilinear)
            .filter(shadow.clone())
            .transform(pose(state))
            .opacity(state.opacity);
        let group = cached(
            caches[1].clone(),
            stack([
                block(40.0, 20.0, Color::from_rgb(0.1, 0.6, 0.3)),
                cached(
                    caches[2].clone(),
                    block(16.0, 16.0, Color::from_rgb(0.8, 0.2, 0.6)),
                )
                .translate(Vector::new(state.member, 22.0))
                .into(),
            ]),
        )
        .filter_quality(FilterQuality::Bilinear)
        .filter(FilterList::new([Filter::Invert(0.8)]))
        .transform(pose(state))
        .opacity(state.opacity);
        stack([
            block(SIZE.width, SIZE.height, Color::WHITE),
            container(alone)
                .padding(iced::Padding {
                    top: 12.0,
                    left: 10.0,
                    right: 0.0,
                    bottom: 0.0,
                })
                .into(),
            container(group)
                .padding(iced::Padding {
                    top: 60.0,
                    left: 70.0,
                    right: 0.0,
                    bottom: 0.0,
                })
                .into(),
        ])
        .into()
    };
    let rest = State {
        at: Vector::new(0.0, 0.0),
        turn: 0.0,
        opacity: 1.0,
        member: 10.0,
        colour: Color::from_rgb(0.9, 0.5, 0.1),
    };
    // Each phase: its frames' states, and the filter runs its first frame
    // takes (the rest take none).
    let moving = |frame: usize| State {
        at: Vector::new(frame as f32 * 3.0, frame as f32 * 1.5),
        turn: frame as f32 * 0.05,
        opacity: 1.0 - frame as f32 * 0.05,
        ..rest
    };
    let moved = moving(6);
    let phases: Vec<(&str, Vec<State>, u64)> = vec![
        ("first", vec![rest; 4], 2),
        ("moving", (1..7).map(moving).collect(), 0),
        (
            "member moved",
            vec![
                State {
                    member: 18.0,
                    ..moved
                };
                4
            ],
            1,
        ),
        (
            "content changed",
            vec![
                State {
                    member: 18.0,
                    colour: Color::from_rgb(0.2, 0.3, 0.9),
                    ..moved
                };
                4
            ],
            1,
        ),
    ];
    let mut renderer = new_renderer();
    let mut cache = user_interface::Cache::default();
    let mut now = Instant::now();
    let mut failures = Vec::new();
    let caches = [
        TextureCache::new(),
        TextureCache::new(),
        TextureCache::new(),
    ];
    let mut previous = rest;
    for (name, states, first_runs) in phases {
        let mut runs = Vec::new();
        for (frame, state) in states.into_iter().enumerate() {
            if state.colour != previous.colour {
                caches[0].invalidate();
            }
            previous = state;
            let fresh = shot(
                &mut new_renderer(),
                scene(
                    state,
                    &[
                        TextureCache::new(),
                        TextureCache::new(),
                        TextureCache::new(),
                    ],
                ),
                SIZE,
            );
            now += Duration::from_millis(16);
            let before = testing::filter_runs();
            let mut ui: UserInterface<'_, (), iced::Theme, Renderer> =
                UserInterface::build(scene(state, &caches), SIZE, cache, &mut renderer);
            let _ = ui.update(
                &[Event::Window(window::Event::RedrawRequested(now))],
                mouse::Cursor::Unavailable,
                &mut renderer,
                &mut clipboard::Null,
                &mut Vec::new(),
            );
            renderer.reset(Rectangle::with_size(SIZE));
            ui.draw(
                &mut renderer,
                &iced::Theme::Light,
                &renderer::Style {
                    text_color: Color::BLACK,
                },
                mouse::Cursor::Unavailable,
            );
            cache = ui.into_cache();
            let retained = renderer.screenshot(
                Size::new(SIZE.width as u32, SIZE.height as u32),
                1.0,
                Color::WHITE,
            );
            runs.push(testing::filter_runs() - before);
            if retained != fresh {
                let differ = retained.iter().zip(&fresh).filter(|(a, b)| a != b).count();
                failures.push(format!(
                    "{name}, frame {frame}: {differ} bytes differ from a fresh window"
                ));
            }
        }
        println!("{name}: filter runs per frame {runs:?}");
        if runs[0] != first_runs || runs[1..].iter().any(|runs| *runs != 0) {
            failures.push(format!(
                "{name}: filter runs per frame {runs:?}, expected {first_runs} then none"
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn a_transform_change_does_not_run_the_filter_again() {
    assert_a_transform_change_does_not_run_the_filter_again(headless_tiny_skia);
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "needs a GPU adapter"]
fn gpu_a_transform_change_does_not_run_the_filter_again() {
    assert_a_transform_change_does_not_run_the_filter_again(|| {
        iced_texture_cache::testing::gpu_permit::weighted(&[], 160, || {
            iced_test::futures::futures::executor::block_on(<Renderer as Headless>::new(
                iced::Font::DEFAULT,
                iced::Pixels(16.0),
                Some("wgpu"),
            ))
        })
        .expect("a GPU adapter is available")
    });
}

#[test]
fn a_filtered_group_records_once_and_follows_changes() {
    assert_a_filtered_group_records_once_and_follows_changes(headless_tiny_skia);
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "needs a GPU adapter"]
fn gpu_a_filtered_group_records_once_and_follows_changes() {
    assert_a_filtered_group_records_once_and_follows_changes(|| {
        iced_texture_cache::testing::gpu_permit::weighted(&[], 160, || {
            iced_test::futures::futures::executor::block_on(<Renderer as Headless>::new(
                iced::Font::DEFAULT,
                iced::Pixels(16.0),
                Some("wgpu"),
            ))
        })
        .expect("a GPU adapter is available")
    });
}
