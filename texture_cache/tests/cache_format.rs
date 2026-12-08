//! D58 and D60: every cache texture on wgpu has ONE format,
//! [`CACHE_FORMAT`](iced_texture_cache::CACHE_FORMAT) (`Rgba8UnormSrgb`),
//! whatever the window presents to. The same content recorded by renderers
//! presenting to `Bgra8UnormSrgb`, `Rgba8UnormSrgb`, `Bgra8Unorm`,
//! `Rgba8Unorm`, `Rgb10a2Unorm` and `Rgba16Float` gives the same cache bytes:
//! translucent quads, a translucent group (opacity, a fractional placement),
//! a filtered picture, a reduction, a live display list replayed into a
//! recording, and a 3D context recorded into a cache. Only the composite onto
//! the window changes with its format.
#![cfg(feature = "wgpu")]
#![allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]

mod gpu {
    use std::sync::Arc;

    use iced_core::Renderer as _;
    use iced_core::renderer::{Headless, Quad};
    use iced_core::{Color, Point, Rectangle, Size};
    use iced_texture_cache::effect::FilterJob;
    use iced_texture_cache::iced_animate::filter::{Filter, FilterList};
    use iced_texture_cache::iced_animate::transform::Matrix3d;
    use iced_texture_cache::iced_animate::values::Length;
    use iced_texture_cache::testing::{force_target_format, texture_bytes, texture_format};
    use iced_texture_cache::{
        CACHE_FORMAT, Composite, ContextPlane, FilterQuality, Renderer, TextureCache,
        TextureRenderer,
    };
    use wgpu::TextureFormat as F;

    const SIDE: Size<u32> = Size {
        width: 24,
        height: 16,
    };

    /// The presentation targets: the 8-bit orders, sRGB and not, the 10-bit
    /// unorm and the float format a swapchain may offer.
    const TARGETS: [F; 6] = [
        F::Bgra8UnormSrgb,
        F::Rgba8UnormSrgb,
        F::Bgra8Unorm,
        F::Rgba8Unorm,
        F::Rgb10a2Unorm,
        F::Rgba16Float,
    ];

    /// A headless wgpu renderer presenting to `target`.
    fn headless(target: F) -> Renderer {
        force_target_format(Some(target));
        let renderer = iced_texture_cache::testing::gpu_permit::weighted(&[], 32, || {
            iced_test::futures::futures::executor::block_on(<Renderer as Headless>::new(
                iced_core::Font::DEFAULT,
                iced_core::Pixels(16.0),
                Some("wgpu"),
            ))
        });
        force_target_format(None);
        renderer.expect("a GPU adapter is available")
    }

    fn whole() -> Rectangle {
        Rectangle::with_size(Size::new(SIDE.width as f32, SIDE.height as f32))
    }

    /// Translucent quads, one colour and alpha per 2 × 2 px block.
    fn quads(r: &mut Renderer) {
        for y in 0..(SIDE.height / 2) as u8 {
            for x in 0..(SIDE.width / 2) as u8 {
                r.fill_quad(
                    Quad {
                        bounds: Rectangle::new(
                            Point::new(f32::from(x) * 2.0, f32::from(y) * 2.0),
                            Size::new(2.0, 2.0),
                        ),
                        ..Quad::default()
                    },
                    Color::from_rgba8(
                        x.wrapping_mul(21),
                        255 - y.wrapping_mul(29),
                        x.wrapping_mul(y).wrapping_mul(13),
                        f32::from(y * 12 + x + 20) / 255.0,
                    ),
                );
            }
        }
    }

    /// A turn by 0.3 rad about the origin, then a move by (2, 1): CSS
    /// `matrix3d`, column-major.
    fn turned() -> Matrix3d {
        let (sin, cos) = 0.3_f32.sin_cos();
        Matrix3d::new([
            cos, sin, 0.0, 0.0, //
            -sin, cos, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            2.0, 1.0, 0.0, 1.0,
        ])
    }

    /// The scene, recorded by `renderer`: each cache's format and bytes.
    fn scene(mut renderer: Renderer) -> Vec<(&'static str, Option<F>, Vec<u8>)> {
        renderer.reset(whole());
        let source = TextureCache::new();
        let _ = renderer.record(&source, SIDE, 1.0, quads);

        // A translucent group: the source composited at opacity ½, and again
        // at ⅓ from a fractional place (a resampled read).
        let group = TextureCache::new();
        let _ = renderer.record(&group, SIDE, 1.0, |r| {
            r.draw_cached(
                &source,
                whole(),
                whole(),
                whole(),
                Composite::new(FilterQuality::Bilinear).opacity(0.5),
            );
            let moved = Rectangle::new(Point::new(3.5, 2.25), whole().size());
            r.draw_cached(
                &source,
                moved,
                moved,
                whole(),
                Composite::new(FilterQuality::Bilinear).opacity(1.0 / 3.0),
            );
        });

        // A filter chain: a blur that halves, and colour functions.
        let filtered = TextureCache::new();
        let plan = iced_texture_cache::effect::Plan::new(
            &FilterList::new([
                Filter::Blur(Length::px(3.0)),
                Filter::Saturate(1.7),
                Filter::Opacity(0.8),
            ]),
            1.0,
        );
        let job = FilterJob::new(Arc::new(plan), (0, 0), SIDE, 1.0, None);
        assert!(
            renderer.filter_texture(&source, &filtered, &job),
            "the filter ran"
        );

        // A reduction.
        let reduced = TextureCache::new();
        assert!(
            renderer.reduce(
                &source,
                &reduced,
                1,
                (0, 0),
                Size::new(SIDE.width / 2, SIDE.height / 2),
                0.5,
                None,
            ),
            "the reduction ran"
        );

        // A live display list, captured, then replayed into a recording.
        let list = renderer.capture(|r| {
            quads(r);
            r.draw_cached(
                &group,
                whole(),
                whole(),
                whole(),
                Composite::new(FilterQuality::Bilinear).opacity(0.6),
            );
        });
        let replayed = TextureCache::new();
        let _ = renderer.record(&replayed, SIDE, 1.0, |r| {
            assert!(r.replay(&list), "the list replays");
        });

        // A 3D context recorded into a cache: two translucent planes, one
        // turned.
        let context = TextureCache::new();
        let _ = renderer.record(&context, SIDE, 1.0, |r| {
            let mut planes = vec![
                ContextPlane::new(source.clone(), whole(), whole(), Matrix3d::IDENTITY),
                ContextPlane::new(group.clone(), whole(), whole(), turned()),
            ];
            planes[0].opacity = 0.7;
            planes[1].opacity = 0.45;
            r.draw_context(&planes, whole());
        });

        [
            ("source", &source),
            ("group", &group),
            ("filtered", &filtered),
            ("reduced", &reduced),
            ("replayed", &replayed),
            ("context", &context),
        ]
        .into_iter()
        .map(|(name, cache)| {
            let format = texture_format(&renderer, cache.id());
            // Read back only 8-bit RGBA textures (four bytes a texel).
            let bytes = if format == Some(CACHE_FORMAT) {
                texture_bytes(&renderer, cache.id())
                    .map(|(_, bytes)| bytes)
                    .unwrap_or_default()
            } else {
                Vec::new()
            };
            (name, format, bytes)
        })
        .collect()
    }

    /// D58/D60, fail-first: every cache is `CACHE_FORMAT`, and holds the
    /// same bytes, under every presentation target.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn caches_hold_one_format_and_the_same_bytes_under_every_target() {
        let reference = scene(headless(CACHE_FORMAT));
        for (name, format, bytes) in &reference {
            assert_eq!(*format, Some(CACHE_FORMAT), "{name} under the cache format");
            let drawn = bytes.chunks(4).filter(|texel| texel[3] > 0).count();
            assert!(drawn > 0, "{name} draws something");
        }
        let mut failures = Vec::new();
        for target in TARGETS {
            for ((name, format, bytes), (_, _, want)) in
                scene(headless(target)).iter().zip(&reference)
            {
                if *format != Some(CACHE_FORMAT) {
                    failures.push(format!("{target:?}: {name} is {format:?}"));
                    continue;
                }
                let differing = bytes
                    .chunks(4)
                    .zip(want.chunks(4))
                    .filter(|(a, b)| a != b)
                    .count();
                if differing > 0 || bytes.len() != want.len() {
                    failures.push(format!(
                        "{target:?}: {name}: {differing} texels differ ({} vs {} bytes)",
                        bytes.len(),
                        want.len()
                    ));
                }
            }
        }
        assert!(failures.is_empty(), "{failures:#?}");
    }
}
