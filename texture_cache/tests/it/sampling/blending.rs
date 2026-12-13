//! Composites on wgpu blend in hardware: source-over of premultiplied
//! linear light, the target's sRGB encoding done by the format. Held to an
//! `f64` model of that operation within the tolerance policy's 2 levels
//! (GPU output against an `f64` reference: the driver's sRGB encode, its
//! `f32` blend and its rounding each may differ from `f64` by a fraction of
//! a level), and the same frame on every presentation format agrees.
#![cfg(all(feature = "wgpu", feature = "image"))]
#![allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]

mod gpu {
    use iced_core::{Color, Point, Rectangle, Renderer as _, Size};
    use iced_texture_cache::testing::{
        force_target_format, force_uncopyable_surface, present_to, texture_bytes,
        write_texture_bytes,
    };
    use iced_texture_cache::{
        Composite, FilterQuality, Renderer, TextureCache, TextureRenderer as _,
    };
    use wgpu::TextureFormat as F;

    /// GPU output against the `f64` model: [`GPU_VS_REFERENCE`].
    ///
    /// [`GPU_VS_REFERENCE`]: luminate_testkit::tolerance::GPU_VS_REFERENCE
    const LEVELS: u8 = luminate_testkit::tolerance::GPU_VS_REFERENCE.levels;

    fn decode(e: f64) -> f64 {
        if e <= 0.040_45 {
            e / 12.92
        } else {
            ((e + 0.055) / 1.055).powf(2.4)
        }
    }

    fn encode(l: f64) -> f64 {
        if l <= 0.003_130_8 {
            l * 12.92
        } else {
            1.055 * l.powf(1.0 / 2.4) - 0.055
        }
    }

    /// An IEEE 754 half float.
    fn f16(bits: u16) -> f64 {
        let exponent = i32::from((bits >> 10) & 0x1f);
        let mantissa = f64::from(bits & 0x3ff);
        let magnitude = match exponent {
            0 => mantissa * 2f64.powi(-24),
            31 => f64::INFINITY,
            _ => (1.0 + mantissa / 1024.0) * 2f64.powi(exponent - 15),
        };
        if bits & 0x8000 == 0 {
            magnitude
        } else {
            -magnitude
        }
    }

    fn linear(k: u8) -> f64 {
        let e = f64::from(k) / 255.0;
        if iced_texture_cache::CACHE_FORMAT.is_srgb() {
            decode(e)
        } else {
            e
        }
    }

    fn encode_target(l: f64) -> f64 {
        if iced_texture_cache::CACHE_FORMAT.is_srgb() {
            encode(l)
        } else {
            l
        }
    }

    /// Source-over of a premultiplied `source` over the stored bytes `under`,
    /// in the active cache format's space (linear light or sRGB-encoded under
    /// `web-colors`).
    fn over(source: [f64; 4], under: [u8; 4]) -> [u8; 4] {
        let a = source[3];
        let mut out = [0; 4];
        for i in 0..3 {
            let l = (source[i] + linear(under[i]) * (1.0 - a)).clamp(0.0, 1.0);
            out[i] = (encode_target(l) * 255.0).round() as u8;
        }
        out[3] = ((a + f64::from(under[3]) / 255.0 * (1.0 - a)) * 255.0).round() as u8;
        out
    }

    /// A stored texel (sRGB-encoded premultiplied colour, linear alpha) as a
    /// composite at `opacity` reads it.
    fn source(texel: [u8; 4], opacity: f64) -> [f64; 4] {
        let a = f64::from(texel[3]) / 255.0;
        let c = |k: u8| linear(k) * opacity;
        [c(texel[0]), c(texel[1]), c(texel[2]), a * opacity]
    }

    fn headless(target: Option<F>) -> Renderer {
        force_target_format(target);
        let renderer = luminate_testkit::gpu::wgpu(32);
        force_target_format(None);
        renderer
    }

    fn nth(bytes: &[u8], i: usize) -> [u8; 4] {
        let at = i * 4;
        [bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]
    }

    fn differs(a: [u8; 4], b: [u8; 4], levels: u8) -> bool {
        a.iter().zip(b).any(|(x, y)| x.abs_diff(y) > levels)
    }

    /// Every premultiplied (colour, alpha) pair: red and blue the colour
    /// byte, green another, alpha the alpha byte, the colour's decode at
    /// most the alpha.
    fn valid_pairs() -> (Vec<u8>, Size<u32>) {
        let mut bytes = Vec::with_capacity(256 * 256 * 4);
        for a in 0..=255_u8 {
            for c in 0..=255_u8 {
                let a_linear = f64::from(a) / 255.0;
                let cap = |k: u8| if linear(k) <= a_linear { k } else { 0 };
                bytes.extend_from_slice(&[cap(c), cap(255 - c), cap(c / 2), a]);
            }
        }
        (bytes, Size::new(256, 256))
    }

    /// `source` composited at `opacity` over what `under` draws, into a new
    /// cache of its size at unit scale; the bytes.
    fn composite(
        renderer: &mut Renderer,
        source: &TextureCache,
        size: Size<u32>,
        opacity: f32,
        under: Option<Color>,
    ) -> Vec<u8> {
        let whole = Rectangle::with_size(Size::new(size.width as f32, size.height as f32));
        let copy = TextureCache::new();
        let _ = renderer.record(&copy, size, 1.0, |r| {
            if let Some(colour) = under {
                r.fill_quad(
                    iced_core::renderer::Quad {
                        bounds: whole,
                        ..iced_core::renderer::Quad::default()
                    },
                    colour,
                );
            }
            r.draw_cached(
                source,
                whole,
                whole,
                whole,
                Composite::new(FilterQuality::Bilinear).opacity(opacity),
            );
        });
        texture_bytes(renderer, copy.id()).expect("recorded").1
    }

    /// Every premultiplied texel, composited at full and half opacity over
    /// transparency and at full opacity over opaque grey, is the model's
    /// source-over within 2 levels (tolerance policy, GPU against `f64`).
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn composites_are_source_over_in_linear_light() {
        let mut renderer = headless(None);
        let cache = TextureCache::new();
        let (pairs, size) = valid_pairs();
        assert!(write_texture_bytes(&mut renderer, &cache, size, &pairs));
        let grey = Color::from_rgb8(119, 119, 119);
        let under_grey = {
            let blank = TextureCache::new();
            let _ = renderer.record(&blank, Size::new(1, 1), 1.0, |r| {
                r.fill_quad(
                    iced_core::renderer::Quad {
                        bounds: Rectangle::with_size(Size::new(1.0, 1.0)),
                        ..iced_core::renderer::Quad::default()
                    },
                    grey,
                );
            });
            nth(
                &texture_bytes(&renderer, blank.id()).expect("recorded").1,
                0,
            )
        };
        for (opacity, under, below) in [
            (1.0, None, [0; 4]),
            (0.5, None, [0; 4]),
            (1.0, Some(grey), under_grey),
        ] {
            let got = composite(&mut renderer, &cache, size, opacity, under);
            let wrong: Vec<_> = pairs
                .chunks(4)
                .enumerate()
                .filter_map(|(i, texel)| {
                    let texel = nth(texel, 0);
                    let want = over(source(texel, f64::from(opacity)), below);
                    let got = nth(&got, i);
                    differs(got, want, LEVELS).then_some((texel, got, want))
                })
                .collect();
            assert!(
                wrong.is_empty(),
                "opacity {opacity} over {below:?}: {} of 65536 off by more than \
                 {LEVELS} levels; first {:?}",
                wrong.len(),
                &wrong[..wrong.len().min(4)]
            );
        }
    }

    const CANVAS: Size<u32> = Size {
        width: 32,
        height: 16,
    };

    /// One frame of composites over a quad and each other, presented to
    /// `format` (`uncopyable`: as to a surface without `COPY_SRC`), in RGBA
    /// order with 8 bits a channel.
    fn presented(format: F, uncopyable: bool) -> Vec<u8> {
        let mut renderer = headless(Some(format));
        let (one, two) = (TextureCache::new(), TextureCache::new());
        let side = Size::new(8, 16);
        assert!(write_texture_bytes(
            &mut renderer,
            &one,
            side,
            &[180, 60, 20, 200].repeat(128)
        ));
        assert!(write_texture_bytes(
            &mut renderer,
            &two,
            side,
            &[30, 200, 90, 150].repeat(128)
        ));
        let canvas = Rectangle::with_size(Size::new(32.0, 16.0));
        renderer.reset(canvas);
        renderer.fill_quad(
            iced_core::renderer::Quad {
                bounds: Rectangle::new(Point::ORIGIN, Size::new(16.0, 16.0)),
                ..iced_core::renderer::Quad::default()
            },
            Color::from_rgb(0.2, 0.4, 0.8),
        );
        for (k, cache, opacity) in [
            (0, &one, 0.5),
            (1, &two, 0.7),
            (2, &one, 1.0),
            (3, &two, 0.3),
        ] {
            let at = Rectangle::new(Point::new(8.0 * k as f32, 0.0), Size::new(8.0, 16.0));
            renderer.draw_cached(
                cache,
                at,
                at,
                canvas,
                Composite::new(FilterQuality::Bilinear).opacity(opacity),
            );
        }
        force_uncopyable_surface(uncopyable);
        let shot = present_to(&mut renderer, CANVAS, 1.0, Color::BLACK, format);
        force_uncopyable_surface(false);
        // `present_to` reads the target back as stored: BGRA for BGRA.
        let mut shot = shot.expect("presented");
        match format {
            F::Bgra8UnormSrgb => {
                for texel in shot.chunks_mut(4) {
                    texel.swap(0, 2);
                }
            }
            // Linear half floats: encoded to sRGB bytes as an sRGB store does.
            F::Rgba16Float => {
                shot = shot
                    .chunks(2)
                    .enumerate()
                    .map(|(i, half)| {
                        let v = f16(u16::from_le_bytes([half[0], half[1]])).clamp(0.0, 1.0);
                        let v = if i % 4 == 3 { v } else { encode(v) };
                        (v * 255.0).round() as u8
                    })
                    .collect();
            }
            _ => {}
        }
        shot
    }

    /// The same frame presented to every format, onto surfaces with and
    /// without `COPY_SRC`: screenshots are RGBA8 whatever the format.
    /// The 8-bit sRGB formats agree exactly (same pipeline, a channel order
    /// apart); `Rgba16Float` within 2 levels (tolerance policy: its frame is
    /// encoded once on readback instead of on every store).
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn every_presentation_format_shows_the_same_frame() {
        let reference = presented(F::Rgba8UnormSrgb, false);
        for (format, levels) in [
            // The same 8-bit sRGB store: EXACT; a half-float target is
            // encoded by the presenter, GPU_VS_REFERENCE.
            (F::Rgba8UnormSrgb, luminate_testkit::tolerance::EXACT.levels),
            (F::Bgra8UnormSrgb, luminate_testkit::tolerance::EXACT.levels),
            (F::Rgba16Float, LEVELS),
        ] {
            for uncopyable in [false, true] {
                let got = presented(format, uncopyable);
                assert_eq!(got.len(), reference.len(), "{format:?}");
                let wrong = (0..got.len() / 4)
                    .filter(|&i| differs(nth(&got, i), nth(&reference, i), levels))
                    .count();
                assert_eq!(
                    wrong, 0,
                    "{format:?} uncopyable={uncopyable}: {wrong} texels off by more than {levels}"
                );
            }
        }
    }

    /// A composite as wide as the device's texture limit draws to its last
    /// column (wgpu validates the viewport against the limit).
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn primitives_as_wide_as_the_texture_limit_draw() {
        let limit = wgpu::Limits::default().max_texture_dimension_2d;
        let size = Size::new(limit, 4);
        let scale = 1.25;
        let logical = Rectangle::with_size(Size::new(limit as f32 / scale, 4.0 / scale));
        let mut renderer = headless(None);
        let cache = TextureCache::new();
        let texels = [180, 60, 20, 200].repeat(256);
        assert!(write_texture_bytes(
            &mut renderer,
            &cache,
            Size::new(64, 4),
            &texels
        ));
        for context in [false, true] {
            let () = renderer
                .begin_frame(iced_texture_cache::FrameTarget::new(size, scale).expect("a target"))
                .expect("begun");
            if context {
                let plane = iced_texture_cache::ContextPlane::new(
                    cache.clone(),
                    logical,
                    logical,
                    iced_texture_cache::iced_animate::transform::Matrix3d::IDENTITY,
                );
                renderer.draw_context(&[plane], logical);
            } else {
                renderer.draw_cached(
                    &cache,
                    logical,
                    logical,
                    logical,
                    Composite::new(FilterQuality::Bilinear),
                );
            }
            let shot = present_to(
                &mut renderer,
                size,
                scale,
                Color::BLACK,
                iced_texture_cache::CACHE_FORMAT,
            )
            .expect("presented");
            for x in [0, limit / 2, limit - 1] {
                let texel = nth(&shot, (limit + x) as usize);
                assert_ne!(texel, [0, 0, 0, 255], "context={context}: column {x} drawn");
            }
        }
    }
}
