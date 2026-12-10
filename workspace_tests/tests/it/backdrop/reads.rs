//! `Layer::backdrop_filter` end to end: what lies behind a pane, in paint
//! order from its backdrop root, filtered and drawn under it — against
//! Chromium's measured behaviour (the item-4 plan's probes, Chromium
//! 158.0.8127.36; Firefox 160 headless rendered no backdrop at all, so its
//! behaviour is unverified) and the independent `f64` reference.

#![allow(clippy::cast_possible_wrap, clippy::cast_sign_loss)]

use std::time::Duration;

use filter_reference as reference;
use iced::advanced::Renderer as _;
use iced::advanced::renderer::Headless;
use iced::advanced::{clipboard, renderer};
use iced::time::Instant;
use iced::widget::container;
use iced::{Color, Event, Rectangle, Size, mouse, window};
use iced_animate::filter::{Filter, FilterList};
use iced_animate::values::Length;
use iced_animate::widget::shape;
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::effect::{Backdrop, BackdropEdge};
use iced_texture_cache::testing::headless_tiny_skia;
use iced_texture_cache::{FilterQuality, Renderer, layer, stack};

type El<'a> = iced_texture_cache::Element<'a, ()>;

/// Draws `root` in a window of `size` at scale 1 and reads it back over
/// white.
fn shot(renderer: &mut Renderer, root: El<'_>, size: Size) -> Vec<u8> {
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
            Color::WHITE,
        );
    }
    out
}

fn pixel(shot: &[u8], width: u32, x: u32, y: u32) -> [u8; 3] {
    let at = ((y * width + x) * 4) as usize;
    [shot[at], shot[at + 1], shot[at + 2]]
}

fn block(width: f32, height: f32, color: Color) -> El<'static> {
    shape().width(width).height(height).fill(color).into()
}

/// An empty pane of `width × height` at `x`, `y`, its backdrop filtered.
fn pane(
    x: f32,
    y: f32,
    width: f32,
    height: f32,
    filter: FilterList,
    backdrop: impl Into<Backdrop>,
) -> El<'static> {
    container(
        layer(shape().width(width).height(height).fill(Color::TRANSPARENT))
            .filter_quality(FilterQuality::Bilinear)
            .backdrop_filter(filter)
            .backdrop(backdrop),
    )
    .padding(iced::Padding {
        top: y,
        left: x,
        right: 0.0,
        bottom: 0.0,
    })
    .into()
}

fn list(filter: Filter) -> FilterList {
    FilterList::new([filter])
}

/// The root: a layer whose own plane is white with black to the left.
fn black_beside(pane: El<'static>) -> El<'static> {
    layer(stack![
        block(200.0, 60.0, Color::WHITE),
        block(100.0, 60.0, Color::BLACK),
        pane,
    ])
    .filter_quality(FilterQuality::Bilinear)
    .into()
}

/// Chromium's probe: a pane 4 px from black, blur(8px), mirrored edges,
/// stays pure white — it never reads past its box. The extension
/// `Surrounding` does read the black.
#[test]
fn mirrored_edges_never_read_past_the_box() {
    let mut renderer = headless_tiny_skia();
    let size = Size::new(200.0, 60.0);
    let blur = list(Filter::Blur(Length::px(8.0)));
    let mirrored = shot(
        &mut renderer,
        black_beside(pane(104.0, 0.0, 96.0, 60.0, blur.clone(), Backdrop::root())),
        size,
    );
    for x in [104, 105, 108, 112, 120, 150, 199] {
        assert_eq!(pixel(&mirrored, 200, x, 30), [255, 255, 255], "x {x}");
    }
    let surrounding = shot(
        &mut renderer,
        black_beside(pane(
            104.0,
            0.0,
            96.0,
            60.0,
            blur,
            Backdrop::root().edge(BackdropEdge::Surrounding),
        )),
        size,
    );
    // Categorical, not a tolerance: the black beside the pane bleeds in,
    // so the pixel is clearly darker than the white the mirror keeps.
    assert!(
        pixel(&surrounding, 200, 105, 30)[0] < 200,
        "{:?}",
        pixel(&surrounding, 200, 105, 30)
    );
}

/// Chromium: the backdrop root stops at an opacity below one (the pane
/// inverts nothing: the black shows), not at a plain container (the pane
/// inverts the black to white).
#[test]
fn the_backdrop_root_stops_at_opacity_only() {
    let mut renderer = headless_tiny_skia();
    let size = Size::new(100.0, 60.0);
    let invert = || list(Filter::Invert(1.0));
    let scene = |opacity: f32| -> El<'static> {
        layer(stack![
            block(100.0, 60.0, Color::BLACK),
            layer(stack![pane(
                10.0,
                10.0,
                40.0,
                40.0,
                invert(),
                Backdrop::root()
            )])
            .filter_quality(FilterQuality::Bilinear)
            .opacity(opacity),
        ])
        .filter_quality(FilterQuality::Bilinear)
        .into()
    };
    let plain = shot(&mut renderer, scene(1.0), size);
    assert_eq!(pixel(&plain, 100, 30, 30), [255, 255, 255]);
    let grouped = shot(&mut renderer, scene(0.99), size);
    assert_eq!(pixel(&grouped, 100, 30, 30), [0, 0, 0]);
}

/// Chromium: the pane's opacity applies to its filtered backdrop —
/// `invert(1)` at opacity 0.5 over (200, 100, 50) is (128, 128, 128) — and
/// a backdrop `hue-rotate(90deg)` gives the bytes the content filter does,
/// (50, 146, 35).
#[test]
fn opacity_applies_to_the_backdrop_and_colours_match_the_content_filter() {
    let mut renderer = headless_tiny_skia();
    let size = Size::new(100.0, 60.0);
    let orange = Color::from_rgb8(200, 100, 50);
    let scene = |filter: Filter, opacity: f32| -> El<'static> {
        layer(stack![
            block(100.0, 60.0, orange),
            container(
                layer(shape().width(40.0).height(40.0).fill(Color::TRANSPARENT))
                    .filter_quality(FilterQuality::Bilinear)
                    .backdrop_filter(list(filter))
                    .opacity(opacity),
            )
            .padding(10.0),
        ])
        .filter_quality(FilterQuality::Bilinear)
        .into()
    };
    let half = shot(&mut renderer, scene(Filter::Invert(1.0), 0.5), size);
    let got = pixel(&half, 100, 30, 30);
    for c in 0..3 {
        assert!(
            got[c].abs_diff(128) <= luminate_testkit::tolerance::ROUNDING.levels,
            "{got:?}"
        );
    }
    let hue = shot(
        &mut renderer,
        scene(Filter::HueRotate(iced::Degrees(90.0)), 1.0),
        size,
    );
    assert_eq!(pixel(&hue, 100, 30, 30), [50, 146, 35]);
    // Beside the pane, the backdrop is as painted.
    assert_eq!(pixel(&hue, 100, 80, 30), [200, 100, 50]);
}

/// Paint order: a member painted before the pane is in its backdrop, one
/// after is not (it draws over the pane instead).
#[test]
fn only_what_is_painted_before_the_pane_is_its_backdrop() {
    let mut renderer = headless_tiny_skia();
    let size = Size::new(100.0, 60.0);
    let scene = |before: bool| -> El<'static> {
        let red = container(layer(block(20.0, 20.0, Color::from_rgb(1.0, 0.0, 0.0)))).padding(
            iced::Padding {
                top: 20.0,
                left: 70.0,
                right: 0.0,
                bottom: 0.0,
            },
        );
        let glass = pane(
            0.0,
            0.0,
            100.0,
            60.0,
            list(Filter::Invert(1.0)),
            Backdrop::root(),
        );
        let content: El<'static> = if before {
            stack![block(100.0, 60.0, Color::WHITE), red, glass].into()
        } else {
            stack![block(100.0, 60.0, Color::WHITE), glass, red].into()
        };
        layer(content)
            .filter_quality(FilterQuality::Bilinear)
            .into()
    };
    // Before: the red inverted to cyan, the white to black.
    let before = shot(&mut renderer, scene(true), size);
    assert_eq!(pixel(&before, 100, 80, 30), [0, 255, 255]);
    assert_eq!(pixel(&before, 100, 10, 10), [0, 0, 0]);
    // After: the red over the inverted white.
    let after = shot(&mut renderer, scene(false), size);
    assert_eq!(pixel(&after, 100, 80, 30), [255, 0, 0]);
    assert_eq!(pixel(&after, 100, 10, 10), [0, 0, 0]);
}

/// A mirrored backdrop blur over an edge against the reference's
/// `blur_mirrored` on the same backdrop, within a step.
#[test]
fn a_backdrop_blur_matches_the_reference() {
    let mut renderer = headless_tiny_skia();
    let size = Size::new(120.0, 60.0);
    for sigma in [3.0_f32, 6.0, 14.0] {
        let scene: El<'static> = layer(stack![
            block(120.0, 60.0, Color::WHITE),
            block(60.0, 60.0, Color::BLACK),
            pane(
                20.0,
                5.0,
                80.0,
                50.0,
                list(Filter::Blur(Length::px(sigma))),
                Backdrop::root()
            ),
        ])
        .filter_quality(FilterQuality::Bilinear)
        .into();
        let got = shot(&mut renderer, scene, size);
        let mut source = reference::Image::new(120, 60);
        for y in 0..60 {
            for x in 0..120 {
                let v = if x < 60 { 0.0 } else { 1.0 };
                source.set(x, y, [v, v, v, 1.0]);
            }
        }
        let want = reference::blur_mirrored(&source, f64::from(sigma), (20, 5, 100, 55));
        let mut worst = 0_u8;
        for y in 5..55 {
            for x in 20..100 {
                let w = (want.at(x, y)[0] * 255.0).round() as u8;
                worst = worst.max(pixel(&got, 120, x as u32, y as u32)[0].abs_diff(w));
            }
        }
        // The software backend against the f64 blur: one 8-bit store.
        assert!(
            worst <= luminate_testkit::tolerance::ROUNDING.levels,
            "σ {sigma}: worst {worst} ({})",
            luminate_testkit::tolerance::ROUNDING.reason
        );
    }
}

/// A quarter-scale pane reads reduced one-unit stripes in its device
/// lattice. The backdrop is stored in that lattice before applying the encoded CSS
/// filter: invert acts on the reduced grey, not on the source stripes.
#[test]
fn a_minified_backdrop_is_reduced_not_aliased() {
    use iced::widget::row;
    use iced_texture_cache::transform::TransformOrigin;
    let stripes = || -> El<'static> {
        row((0..400).map(|i| {
            block(
                1.0,
                200.0,
                if i % 2 == 0 {
                    Color::BLACK
                } else {
                    Color::WHITE
                },
            )
        }))
        .into()
    };
    let scene = |invert| -> El<'static> {
        layer(stack![
            stripes(),
            pane(
                100.0,
                40.0,
                200.0,
                120.0,
                list(Filter::Invert(invert)),
                Backdrop::root()
            ),
        ])
        .filter_quality(FilterQuality::Bilinear)
        .scale(0.25)
        .transform_origin(TransformOrigin::TOP_LEFT)
        .into()
    };
    // Wide enough to lay the root out whole; it shows a quarter as wide.
    let size = Size::new(420.0, 210.0);
    let control = shot(&mut headless_tiny_skia(), scene(0.0), size);
    let shot = shot(&mut headless_tiny_skia(), scene(1.0), size);
    // The pane covers x 25..75, y 10..40; inside it, a row of greys.
    let row: Vec<u8> = (30..70).map(|x| pixel(&shot, 420, x, 25)[0]).collect();
    let (low, high) = (*row.iter().min().unwrap(), *row.iter().max().unwrap());
    println!("minified backdrop: {low}..{high}");
    // Every pixel is one store of the same reduced grey (ROUNDING each way).
    assert!(
        high - low <= 2 * luminate_testkit::tolerance::ROUNDING.levels,
        "aliased: {row:?} ({})",
        luminate_testkit::tolerance::ROUNDING.reason
    );
    // Each quarter-scale pixel covers two black and two white stripes.
    // Encode their half-linear average with the independent IEC sRGB
    // equation, then invert the intentionally stored encoded byte.
    let reduced = (255.0 * (1.055 * 0.5_f64.powf(1.0 / 2.4) - 0.055)).round() as u8;
    assert_eq!(reduced, 188);
    let inverted = 255 - reduced;
    let beside = pixel(&shot, 420, 15, 25)[0];
    assert!(
        beside.abs_diff(188) <= luminate_testkit::tolerance::ROUNDING.levels,
        "the root's own: {beside}"
    );
    for x in 30..70 {
        assert_eq!(
            pixel(&control, 420, x, 25),
            [reduced; 3],
            "identity backdrop at {x} preserves the reduced root"
        );
        assert_eq!(
            pixel(&shot, 420, x, 25),
            [inverted; 3],
            "invert at {x} follows the stored device-lattice backdrop"
        );
    }
}

/// A pane turned in 3D (`perspective(150px) rotateY(35deg)`, drawn flat):
/// each of its pixels shows, inverted, what lies behind that very pixel —
/// the backdrop is read through the pane's projection, not through its
/// 4×4 inverse with depth dropped. Over stripes 6 px wide, a pixel the
/// pane fully covers, in the middle of a stripe, is that stripe inverted.
fn assert_a_turned_pane_reads_what_lies_behind_it(renderer: fn() -> Renderer) {
    use iced::Degrees;
    use iced::widget::row;
    use iced_texture_cache::transform::TransformList;
    let size = Size::new(200.0, 100.0);
    let colors = [
        Color::from_rgb8(200, 40, 40),
        Color::from_rgb8(40, 180, 60),
        Color::from_rgb8(30, 60, 220),
    ];
    let stripes =
        || -> El<'static> { row((0..34).map(|i| block(6.0, 100.0, colors[i % 3]))).into() };
    let turned = |content: Color, filter: FilterList| -> El<'static> {
        container(
            layer(block(100.0, 60.0, content))
                .filter_quality(FilterQuality::Bilinear)
                .transform(
                    TransformList::new()
                        .perspective(150.0)
                        .rotate_y(Degrees(35.0)),
                )
                .backdrop_filter(filter),
        )
        .padding(iced::Padding {
            top: 20.0,
            left: 50.0,
            right: 0.0,
            bottom: 0.0,
        })
        .into()
    };
    let scene = |pane: El<'static>| -> El<'static> {
        layer(stack![stripes(), pane])
            .filter_quality(FilterQuality::Bilinear)
            .into()
    };
    let plain = shot(&mut renderer(), scene(stripes()), size);
    let got = shot(
        &mut renderer(),
        scene(turned(Color::TRANSPARENT, list(Filter::Invert(1.0)))),
        size,
    );
    // Where the pane covers fully: its own content drawn opaque black.
    let mask = shot(
        &mut renderer(),
        scene(turned(Color::BLACK, FilterList::none())),
        size,
    );
    let (mut checked, mut worst) = (0, 0_u8);
    for y in 2..98_u32 {
        for x in 2..198_u32 {
            let covered = (-2..=2_i32).all(|d| {
                (-2..=2_i32).all(|e| {
                    pixel(&mask, 200, (x as i32 + d) as u32, (y as i32 + e) as u32) == [0, 0, 0]
                })
            });
            // In the middle of a stripe: flat 2 px either side.
            let here = pixel(&plain, 200, x, y);
            let flat = (-2..=2_i32).all(|d| pixel(&plain, 200, (x as i32 + d) as u32, y) == here);
            if !covered || !flat {
                continue;
            }
            let want = here.map(|c| 255 - c);
            let got = pixel(&got, 200, x, y);
            let diff = (0..3).map(|c| got[c].abs_diff(want[c])).max().unwrap_or(0);
            worst = worst.max(diff);
            checked += 1;
            // The stripe inverted is the reference; on wgpu the backdrop
            // passes through its sRGB storage and blending.
            assert!(
                diff <= luminate_testkit::tolerance::GPU_VS_REFERENCE.levels,
                "({x}, {y}): {got:?}, the stripe behind inverted is {want:?} ({})",
                luminate_testkit::tolerance::GPU_VS_REFERENCE.reason
            );
        }
    }
    println!("turned pane: {checked} pixels, worst {worst} steps");
    assert!(checked > 500, "{checked} pixels checked");
}

#[test]
fn a_turned_pane_reads_what_lies_behind_it() {
    assert_a_turned_pane_reads_what_lies_behind_it(headless_tiny_skia);
}

use luminate_testkit::space;

const SURROUNDING: &str = "surrounding blur 5";

fn scenes(filtered: bool) -> Vec<(&'static str, El<'static>, Size)> {
    let pick = |filter: Filter| {
        if filtered {
            list(filter)
        } else {
            FilterList::none()
        }
    };
    let backdrop = |filter: Filter, backdrop: Backdrop| -> El<'static> {
        layer(stack![
            block(160.0, 80.0, Color::WHITE),
            block(70.0, 80.0, Color::from_rgb8(200, 100, 50)),
            // Exact bytes: a colour on a rounding tie (0.1 is 25.5) fills
            // differently on the two backends before any filter.
            container(layer(block(20.0, 20.0, Color::from_rgb8(26, 51, 230)))).padding(30.0),
            pane(20.0, 10.0, 110.0, 60.0, pick(filter), backdrop),
        ])
        .filter_quality(FilterQuality::Bilinear)
        .into()
    };
    let size = Size::new(160.0, 80.0);
    vec![
        (
            "mirrored blur 3",
            backdrop(Filter::Blur(Length::px(3.0)), Backdrop::root().into()),
            size,
        ),
        (
            "mirrored blur 13 (reduced)",
            backdrop(Filter::Blur(Length::px(13.0)), Backdrop::root().into()),
            size,
        ),
        (
            "mirrored blur 300 (periodic mean)",
            backdrop(Filter::Blur(Length::px(300.0)), Backdrop::root().into()),
            size,
        ),
        (
            SURROUNDING,
            backdrop(
                Filter::Blur(Length::px(5.0)),
                Backdrop::root().edge(BackdropEdge::Surrounding).into(),
            ),
            size,
        ),
        (
            "invert",
            backdrop(Filter::Invert(1.0), Backdrop::root().into()),
            size,
        ),
    ]
}

mod gpu {
    use super::*;

    const GPU_MIB: &[(&str, u64)] = &[];

    fn headless_wgpu() -> Renderer {
        luminate_testkit::gpu::wgpu_for(GPU_MIB, 160)
    }

    /// How far a filtered picture must be from the unfiltered one somewhere,
    /// in 8-bit levels, to show the backdrop filter ran: past any rounding
    /// (`CROSS_BACKEND`, 8), well short of the scenes' smallest effect.
    const VISIBLE_EFFECT: u8 = 20;

    fn worst(a: &[u8], b: &[u8]) -> u8 {
        a.iter()
            .zip(b)
            .map(|(x, y)| x.abs_diff(*y))
            .max()
            .unwrap_or(0)
    }

    /// Surrounding blur reads transparent black beyond the painted root. Both
    /// backends blur the same encoded premultiplied input, then composite
    /// their stored result `source-over` the underlying destination pixel
    /// `plain[i]` in their respective blending spaces (encoded premultiplied
    /// sRGB on CPU, linear light on wgpu) per W3C Filter Effects Level 2 §2.1
    /// Step 7.
    fn assert_surrounding_blur(cpu: &[u8], gpu: &[u8], plain: &[u8], size: Size) {
        let (width, height) = (size.width as usize, size.height as usize);
        let [cpu, gpu, plain] = [cpu, gpu, plain].map(|shot| {
            assert_eq!(shot.len(), width * height * 4);
            shot.as_chunks::<4>().0
        });
        let mut source = reference::Image::new(width, height);
        for (i, rgba) in plain.iter().enumerate() {
            assert_eq!(rgba[3], 255);
            let pixel = rgba.map(|c| f64::from(c) / 255.0);
            source.set(i % width, i / width, pixel);
        }
        let blurred = reference::blur(&source, 5.0);
        for (i, (cpu, gpu)) in cpu.iter().zip(gpu).enumerate() {
            let (x, y) = (i % width, i / width);
            if !(20..130).contains(&x) || !(10..70).contains(&y) {
                assert_eq!(cpu, &plain[i], "outside pane ({x}, {y})");
                assert_eq!(cpu, gpu, "outside pane ({x}, {y})");
                continue;
            }
            let working = blurred
                .at(x as i64, y as i64)
                .map(|v| (255.0 * v).round() as u8);
            let alpha = working[3];
            assert_eq!((cpu[3], gpu[3]), (255, 255));
            if alpha == 255 {
                // Opaque: both store the same encoded blur, each rounded once.
                assert!(
                    worst(cpu, gpu) <= luminate_testkit::tolerance::ROUNDING.levels,
                    "opaque ({x}, {y}): {cpu:?}, {gpu:?} ({})",
                    luminate_testkit::tolerance::ROUNDING.reason
                );
            }
            for c in 0..3 {
                let under = f64::from(255 - alpha) / 255.0;
                let encoded =
                    (f64::from(working[c]) + f64::from(plain[i][c]) * under).round() as u8;
                let stored = space::glass::carried(working[c], alpha);
                let linear = (space::decode(f64::from(stored) / 255.0)
                    + space::decode(f64::from(plain[i][c]) / 255.0) * under)
                    .clamp(0.0, 1.0);
                let srgb = (255.0 * space::encode(linear)).round() as u8;
                assert!(
                    cpu[c].abs_diff(encoded) <= luminate_testkit::tolerance::ROUNDING.levels,
                    "CPU ({x}, {y}) channel {c}: {cpu:?}, want {encoded}"
                );
                // GPU_VS_REFERENCE: GPU output against an f64 reference, <= 2 levels
                // (llvmpipe's blur weights and sRGB store round apart from
                // Intel's by one level more).
                assert!(
                    gpu[c].abs_diff(srgb) <= luminate_testkit::tolerance::GPU_VS_REFERENCE.levels,
                    "GPU ({x}, {y}) channel {c}: {gpu:?}, want {srgb}"
                );
            }
        }
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn gpu_a_turned_pane_reads_what_lies_behind_it() {
        assert_a_turned_pane_reads_what_lies_behind_it(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn both_backends_draw_backdrops_alike() {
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
            println!(
                "gpu: backdrop {name} unfiltered: {} bytes differ between the backends",
                unfiltered
                    .iter()
                    .zip(&unfiltered_cpu)
                    .filter(|(x, y)| x != y)
                    .count()
            );
            if let Some(dir) = std::env::var_os("FILTER_DUMP") {
                let dir = std::path::PathBuf::from(dir);
                for (suffix, image) in [("cpu", &cpu), ("gpu", &wgpu)] {
                    let mut ppm = format!("P6 {} {} 255\n", size.width, size.height).into_bytes();
                    ppm.extend(image.chunks(4).flat_map(|p| [p[0], p[1], p[2]]));
                    let file = format!("backdrop-{}-{suffix}.ppm", name.replace(' ', "_"));
                    std::fs::write(dir.join(file), ppm).unwrap();
                }
            }
            let between = worst(&cpu, &wgpu);
            let differing = cpu.iter().zip(&wgpu).filter(|(x, y)| x != y).count();
            let effect = worst(&wgpu, &unfiltered);
            println!(
                "gpu: backdrop {name}: worst {between} steps ({differing} bytes differ); the filter moves {effect}"
            );
            assert_eq!(worst(&unfiltered, &unfiltered_cpu), 0, "{name} input");
            if name == SURROUNDING {
                assert_surrounding_blur(&cpu, &wgpu, &unfiltered, size);
            } else {
                // Both backends filter the same stored bytes; each result is
                // one 8-bit store of it.
                assert!(
                    between <= luminate_testkit::tolerance::ROUNDING.levels,
                    "{name}: {between} steps between the backends ({})",
                    luminate_testkit::tolerance::ROUNDING.reason
                );
            }
            assert!(
                effect >= VISIBLE_EFFECT,
                "{name}: no backdrop drawn? ({effect} levels from the unfiltered picture)"
            );
        }
    }
}
