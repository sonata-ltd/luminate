//! D70 and D72 on wgpu: every blend luminate performs (composites,
//! gradients, the 3D context) is the one exact blend (`shader/blend.wgsl`),
//! in its draw order, on every presentation target; iced's own primitives
//! (text, images, quads) keep iced's blending, so where a luminate draw lies
//! over them the test takes what iced stored as the destination (a frame
//! without the luminate draw) and holds the luminate draw to an independent
//! `f64` model of source-over in linear light, stored to the nearest
//! encoded byte (ties up), over exactly those bytes.
//!
//! D72: a genuine identity composite copies the stored bytes exactly;
//! anything else holds its source to a premultiplied colour in the working
//! space (linear, the stored alpha), and colours whose encoded byte exceeds
//! their alpha byte but whose decode does not exceed the alpha are not
//! clamped.
#![cfg(all(feature = "wgpu", feature = "image"))]
#![allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]

mod gpu {
    use std::sync::Arc;

    use iced_core::image::{self, Renderer as _};
    use iced_core::renderer::Headless;
    use iced_core::text::{Alignment, LineHeight, Renderer as _, Shaping, Text, Wrapping};
    use iced_core::{Color, Font, Pixels, Point, Rectangle, Renderer as _, Size, alignment};
    use iced_texture_cache::iced_animate::gradient::{Encoding, Gradient, LineOffset, Side};
    use iced_texture_cache::testing::{
        blend_counts, composition_runs, composition_runs_enabled, force_target_format,
        force_uncopyable_surface, force_uncopyable_surface_enabled, legacy_frame_format,
        legacy_frame_format_enabled, present_to, presentation_counts, texture_bytes,
        write_texture_bytes,
    };
    #[cfg(feature = "tiny-skia")]
    use iced_texture_cache::testing::{exact_coverage, exact_coverage_enabled};
    use iced_texture_cache::{
        Composite, FilterQuality, GradientCache, GradientPaint, GradientRenderer as _, Renderer,
        TextureCache, TextureRenderer as _,
    };
    use wgpu::TextureFormat as F;

    struct RestoreExactBlend {
        composition_runs: bool,
        #[cfg(feature = "tiny-skia")]
        exact_coverage: bool,
        legacy_frame_format: bool,
        uncopyable_surface: bool,
    }

    impl RestoreExactBlend {
        fn new() -> Self {
            Self {
                composition_runs: composition_runs_enabled(),
                #[cfg(feature = "tiny-skia")]
                exact_coverage: exact_coverage_enabled(),
                legacy_frame_format: legacy_frame_format_enabled(),
                uncopyable_surface: force_uncopyable_surface_enabled(),
            }
        }
    }

    impl Drop for RestoreExactBlend {
        fn drop(&mut self) {
            composition_runs(self.composition_runs);
            #[cfg(feature = "tiny-skia")]
            exact_coverage(self.exact_coverage);
            legacy_frame_format(self.legacy_frame_format);
            force_uncopyable_surface(self.uncopyable_surface);
        }
    }

    // ---------------------------------------------------------------- model

    /// The sRGB decode (IEC 61966-2-1), encoded `0..=1` to linear.
    fn decode(e: f64) -> f64 {
        if e <= 0.040_45 {
            e / 12.92
        } else {
            ((e + 0.055) / 1.055).powf(2.4)
        }
    }

    /// The sRGB encode, linear `0..=1` to encoded.
    fn encode(l: f64) -> f64 {
        if l <= 0.003_130_8 {
            l * 12.92
        } else {
            1.055 * l.powf(1.0 / 2.4) - 0.055
        }
    }

    /// A byte's decode.
    fn linear(k: u8) -> f64 {
        decode(f64::from(k) / 255.0)
    }

    /// How close `steps` (a value in byte units) is to a rounding tie.
    fn tie_distance(steps: f64) -> f64 {
        (steps - steps.floor() - 0.5).abs()
    }

    /// Nearer than this (in steps) to a tie, a pixel is not asserted: the
    /// shader's `f32` source and the model's `f64` may round apart there.
    const MARGIN: f64 = 1e-3;

    /// D85: whether colour byte `k` at alpha byte `a` is a premultiplied
    /// colour (decoded colour at most the alpha), by the inverse transfer:
    /// `k/255 ≤ encode(a/255)`; never within `f64` noise of the limit
    /// (asserted).
    fn valid(k: u8, a: u8) -> bool {
        let margin = f64::from(k) / 255.0 - encode(f64::from(a) / 255.0);
        assert!(
            margin.abs() > 1e-9 || (k == a && (a == 0 || a == 255)),
            "{k} at {a} lies on the limit"
        );
        margin <= 1e-9
    }

    /// D85: the largest valid colour byte at alpha byte `a`.
    fn cap(a: u8) -> u8 {
        static CAPS: std::sync::OnceLock<Vec<u8>> = std::sync::OnceLock::new();
        CAPS.get_or_init(|| {
            (0..=255_u8)
                .map(|a| (0..=255_u8).rev().find(|&k| valid(k, a)).unwrap_or(0))
                .collect()
        })[usize::from(a)]
    }

    /// Source-over in linear light: `source` (premultiplied linear colour,
    /// alpha) over the stored bytes `under`; the stored bytes (D85: alpha to
    /// nearest, then each colour the nearest VALID at that alpha), `None`
    /// where any channel lies within `MARGIN` of a tie.
    fn over(source: [f64; 4], under: [u8; 4]) -> Option<[u8; 4]> {
        let a = source[3];
        let mut out = [0; 4];
        let steps = a * 255.0 + f64::from(under[3]) * (1.0 - a);
        if tie_distance(steps) < MARGIN {
            return None;
        }
        out[3] = steps.round() as u8;
        for i in 0..3 {
            let steps = encode((source[i] + linear(under[i]) * (1.0 - a)).min(1.0)) * 255.0;
            if tie_distance(steps) < MARGIN {
                return None;
            }
            out[i] = (steps.round() as u8).min(cap(out[3]));
        }
        Some(out)
    }

    /// A stored texel as a composite of it at `opacity` reads it, held to a
    /// premultiplied colour in the working space (each colour at most the
    /// stored alpha).
    fn composite_source(texel: [u8; 4], opacity: f64) -> [f64; 4] {
        let a = f64::from(texel[3]) / 255.0;
        let c = |k: u8| linear(k).min(a) * opacity;
        [c(texel[0]), c(texel[1]), c(texel[2]), a * opacity]
    }

    /// A stored texel as a source, unheld (a gradient's own quantised
    /// output: its colour is the decode of its byte, its alpha its byte's).
    fn stored_source(texel: [u8; 4]) -> [f64; 4] {
        [
            linear(texel[0]),
            linear(texel[1]),
            linear(texel[2]),
            f64::from(texel[3]) / 255.0,
        ]
    }

    // ------------------------------------------------------------ renderers

    /// A headless wgpu renderer presenting to `target` (`None`: the default,
    /// the cache format).
    fn headless(target: Option<F>) -> Renderer {
        force_target_format(target);
        let renderer = iced_texture_cache::testing::gpu_permit::weighted(&[], 32, || {
            iced_test::futures::futures::executor::block_on(<Renderer as Headless>::new(
                Font::DEFAULT,
                Pixels(16.0),
                Some("wgpu"),
            ))
        });
        force_target_format(None);
        renderer.expect("a GPU adapter is available")
    }

    /// Texel `i` of packed RGBA bytes.
    fn nth(bytes: &[u8], i: usize) -> [u8; 4] {
        let at = i * 4;
        [bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]
    }

    fn texel_at(bytes: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
        nth(bytes, (y * width + x) as usize)
    }

    // ------------------------------------------------------------------ D72

    /// Every (colour, alpha) pair, one texel each: red and blue the colour
    /// byte (and its complement in green), alpha the alpha byte. Most are
    /// no premultiplied colour (decode past alpha); many are valid with the
    /// colour byte above the alpha byte.
    fn every_pair() -> Vec<u8> {
        let mut bytes = Vec::with_capacity(256 * 256 * 4);
        for a in 0..=255_u8 {
            for c in 0..=255_u8 {
                bytes.extend_from_slice(&[c, 255 - c, c, a]);
            }
        }
        bytes
    }

    const PAIRS: Size<u32> = Size {
        width: 256,
        height: 256,
    };

    /// `source` composited into a new, transparent cache of its size at
    /// `opacity`, whole texels at unit scale; the copy's bytes.
    fn composite_into_new(renderer: &mut Renderer, source: &TextureCache, opacity: f32) -> Vec<u8> {
        let whole = Rectangle::with_size(Size::new(PAIRS.width as f32, PAIRS.height as f32));
        let copy = TextureCache::new();
        let _ = renderer.record(&copy, PAIRS, 1.0, |r| {
            r.draw_cached(
                source,
                whole,
                whole,
                whole,
                Composite::new(FilterQuality::Bilinear).opacity(opacity),
            );
        });
        texture_bytes(renderer, copy.id())
            .expect("the copy is recorded")
            .1
    }

    /// D72: an identity composite (whole texels, unit scale, full opacity
    /// and coverage, transparent destination, the cache format both sides)
    /// stores every one of the 65 536 (colour, alpha) pairs exactly as it
    /// was stored, invalid ones (`[241, ·, ·, 223]`, iced's) included: no
    /// arithmetic, no hold. Fail-first: red with the identity copy off
    /// (`testing::identity_copies(false)`: 35 988 texels changed, Intel and
    /// llvmpipe; the probe that set it is removed).
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn an_identity_composite_copies_every_stored_byte() {
        let mut renderer = headless(None);
        let source = TextureCache::new();
        let want = every_pair();
        assert!(write_texture_bytes(&mut renderer, &source, PAIRS, &want));
        let written = texture_bytes(&renderer, source.id()).expect("written").1;
        assert_eq!(written, want, "the texels are stored as written");
        let got = composite_into_new(&mut renderer, &source, 1.0);
        let differing: Vec<_> = want
            .chunks(4)
            .zip(got.chunks(4))
            .filter(|(a, b)| a != b)
            .map(|(a, b)| (a.to_vec(), b.to_vec()))
            .collect();
        assert!(
            differing.is_empty(),
            "{} of 65536 texels changed; first {:?}",
            differing.len(),
            &differing[..differing.len().min(4)]
        );
    }

    /// D72: a composite that really blends (opacity ½ over transparency;
    /// full opacity over an opaque grey) holds every texel to a
    /// premultiplied colour in the working space first: the bytes are the
    /// model's for the HELD source, `[241, ·, ·, 223]` included.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn non_identity_composites_hold_to_the_working_space() {
        let mut renderer = headless(None);
        let source = TextureCache::new();
        let pairs = every_pair();
        assert!(write_texture_bytes(&mut renderer, &source, PAIRS, &pairs));

        // At opacity ½ over transparency.
        let half = composite_into_new(&mut renderer, &source, 0.5);
        // At full opacity over opaque grey (a destination: no identity).
        let whole = Rectangle::with_size(Size::new(PAIRS.width as f32, PAIRS.height as f32));
        let grey = TextureCache::new();
        let _ = renderer.record(&grey, PAIRS, 1.0, |r| {
            r.fill_quad(
                iced_core::renderer::Quad {
                    bounds: whole,
                    ..iced_core::renderer::Quad::default()
                },
                Color::from_rgb8(119, 119, 119),
            );
            r.draw_cached(
                &source,
                whole,
                whole,
                whole,
                Composite::new(FilterQuality::Bilinear),
            );
        });
        let over_grey = texture_bytes(&renderer, grey.id()).expect("recorded").1;
        // What iced's quad stored under it (the same quad alone).
        let plain = TextureCache::new();
        let _ = renderer.record(&plain, PAIRS, 1.0, |r| {
            r.fill_quad(
                iced_core::renderer::Quad {
                    bounds: whole,
                    ..iced_core::renderer::Quad::default()
                },
                Color::from_rgb8(119, 119, 119),
            );
        });
        let under = texture_bytes(&renderer, plain.id()).expect("recorded").1;

        let mut checked = 0;
        let mut wrong = Vec::new();
        for (i, texel) in pairs.chunks(4).enumerate() {
            let texel = [texel[0], texel[1], texel[2], texel[3]];
            let below = nth(&under, i);
            let (lone, grey) = (composite_source(texel, 0.5), composite_source(texel, 1.0));
            for (got, want) in [
                (nth(&half, i), over(lone, [0; 4])),
                (nth(&over_grey, i), over(grey, below)),
            ] {
                let Some(want) = want else { continue };
                checked += 1;
                if got != want {
                    wrong.push((texel, got, want));
                }
            }
        }
        // iced's texel, explicitly: over grey at full opacity its held red
        // (0.87451) stores 243, where the unheld decode (0.87964) would
        // store 244.
        let i = 223 * 256 + 241;
        let grey = nth(&under, i);
        let held = over(composite_source([241, 14, 241, 223], 1.0), grey).expect("off ties");
        let unheld = over(stored_source([241, 14, 241, 223]), grey).expect("off ties");
        assert_eq!((grey[0], held[0], unheld[0]), (119, 243, 244));
        assert_eq!(over_grey[i * 4], held[0]);
        assert!(checked > 90_000, "{checked}");
        assert!(
            wrong.is_empty(),
            "{} wrong of {checked}; first {:?}",
            wrong.len(),
            &wrong[..wrong.len().min(4)]
        );
    }

    /// D72: valid colours whose encoded byte exceeds their alpha byte
    /// (`200` at `150`: decode 0.578 within 0.588) are not clamped by a
    /// blending composite: over opaque grey at full opacity their bytes are
    /// the model's for the UNHELD source, and over transparency at ½ too.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn valid_colours_above_their_alpha_byte_are_not_clamped() {
        let mut renderer = headless(None);
        let source = TextureCache::new();
        let pairs = every_pair();
        assert!(write_texture_bytes(&mut renderer, &source, PAIRS, &pairs));
        let half = composite_into_new(&mut renderer, &source, 0.5);
        let mut checked = 0;
        let mut wrong = Vec::new();
        for (i, texel) in pairs.chunks(4).enumerate() {
            let texel = [texel[0], texel[1], texel[2], texel[3]];
            let a = f64::from(texel[3]) / 255.0;
            // Valid, with the colour byte past the alpha byte, on red.
            if texel[0] <= texel[3] || linear(texel[0]) > a || linear(texel[1]) > a {
                continue;
            }
            let unheld = stored_source(texel).map(|v| v * 0.5);
            let Some(want) = over(unheld, [0; 4]) else {
                continue;
            };
            checked += 1;
            let got = nth(&half, i);
            if got != want {
                wrong.push((texel, got, want));
            }
        }
        assert!(checked > 3_000, "{checked}");
        assert!(
            wrong.is_empty(),
            "{} wrong of {checked}; first {:?}",
            wrong.len(),
            &wrong[..wrong.len().min(4)]
        );
    }

    // ------------------------------------------------------------------ D85

    /// D85: every arithmetic store is a premultiplied colour at its final
    /// stored alpha, the nearest valid to the exact source-over. Every
    /// (colour, alpha) pair composited at ½ over transparency, and at ½
    /// over valid translucent texels (each at its alpha's cap, the most
    /// colour a valid texel holds: written raw, copied in by an identity
    /// composite, which keeps their bytes). Validity is asserted on every
    /// texel; the model's bytes off ties.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn every_arithmetic_store_is_the_nearest_valid_colour() {
        let mut renderer = headless(None);
        let source = TextureCache::new();
        let pairs = every_pair();
        assert!(write_texture_bytes(&mut renderer, &source, PAIRS, &pairs));
        let translucent = TextureCache::new();
        let mut unders = Vec::with_capacity(pairs.len());
        for y in 0..PAIRS.height {
            for x in 0..PAIRS.width {
                let a = ((x * 7 + y * 13) % 256) as u8;
                unders.extend_from_slice(&[cap(a), cap(a) / 2, 0, a]);
            }
        }
        assert!(write_texture_bytes(
            &mut renderer,
            &translucent,
            PAIRS,
            &unders
        ));

        let half = composite_into_new(&mut renderer, &source, 0.5);
        let whole = Rectangle::with_size(Size::new(PAIRS.width as f32, PAIRS.height as f32));
        let layered = TextureCache::new();
        let _ = renderer.record(&layered, PAIRS, 1.0, |r| {
            r.draw_cached(
                &translucent,
                whole,
                whole,
                whole,
                Composite::new(FilterQuality::Bilinear),
            );
            r.draw_cached(
                &source,
                whole,
                whole,
                whole,
                Composite::new(FilterQuality::Bilinear).opacity(0.5),
            );
        });
        let over_translucent = texture_bytes(&renderer, layered.id()).expect("recorded").1;

        let (mut checked, mut held) = (0, 0);
        let mut invalid = Vec::new();
        let mut wrong = Vec::new();
        for (i, texel) in pairs.chunks(4).enumerate() {
            let texel = [texel[0], texel[1], texel[2], texel[3]];
            let lone = composite_source(texel, 0.5);
            for (got, under) in [
                (nth(&half, i), [0; 4]),
                (nth(&over_translucent, i), nth(&unders, i)),
            ] {
                if (0..3).any(|c| !valid(got[c], got[3])) {
                    invalid.push((texel, under, got));
                }
                let Some(want) = over(lone, under) else {
                    continue;
                };
                checked += 1;
                let unheld = (0..3).any(|c| {
                    let a = lone[3];
                    let steps = encode((lone[c] + linear(under[c]) * (1.0 - a)).min(1.0)) * 255.0;
                    steps.round() as u8 > want[c]
                });
                if unheld {
                    held += 1;
                }
                if got != want {
                    wrong.push((texel, under, got, want));
                }
            }
        }
        assert!(
            invalid.is_empty(),
            "{} stores past their alpha; first {:?}",
            invalid.len(),
            &invalid[..invalid.len().min(4)]
        );
        // Of 131 072 stores, the odd alphas at ½ over transparency are exact
        // alpha ties (A/2): the model leaves those to the validity check.
        assert!(checked > 90_000, "{checked}");
        assert!(held > 1_000, "{held} stores held at the cap");
        assert!(
            wrong.is_empty(),
            "{} wrong of {checked}; first {:?}",
            wrong.len(),
            &wrong[..wrong.len().min(4)]
        );
    }

    // ------------------------------------------------------------------ D70

    const CANVAS: Size<u32> = Size {
        width: 32,
        height: 16,
    };

    /// The block `k` (0..4) of the canvas: 8 × 16 logical (= device) pixels.
    fn block(k: u32) -> Rectangle {
        Rectangle::new(Point::new(8.0 * k as f32, 0.0), Size::new(8.0, 16.0))
    }

    fn canvas() -> Rectangle {
        Rectangle::with_size(Size::new(CANVAS.width as f32, CANVAS.height as f32))
    }

    /// The composited texels: one colour per cache.
    const T1: [u8; 4] = [180, 60, 20, 200];
    const T2: [u8; 4] = [30, 200, 90, 150];

    /// A flat gradient of `color` over `rect` (two equal stops: no dither).
    fn gradient(renderer: &mut Renderer, color: Color, rect: Rectangle) {
        let g = Gradient::linear(Side::Right)
            .stop_at(color, LineOffset::amount(0.0))
            .stop_at(color, LineOffset::amount(1.0));
        let resolved = Arc::new(g.resolve_for(rect.size(), Encoding::Linear).expect("valid"));
        let paint = GradientPaint::new(resolved, rect)
            .with_gradient_box(rect)
            .with_dither(false);
        renderer.draw_gradient(&paint, &GradientCache::default());
    }

    const G1: Color = Color::from_rgba(0.2, 0.6, 0.9, 0.6);
    const G2: Color = Color::from_rgba(0.9, 0.3, 0.1, 0.45);

    fn text(renderer: &mut Renderer) {
        renderer.fill_text(
            Text {
                content: "Wg".to_owned(),
                bounds: Size::new(8.0, 16.0),
                size: Pixels(13.0),
                line_height: LineHeight::Relative(1.2),
                font: Font::DEFAULT,
                align_x: Alignment::Left,
                align_y: alignment::Vertical::Top,
                shaping: Shaping::Advanced,
                wrapping: Wrapping::None,
            },
            block(2).position(),
            Color::from_rgba(0.1, 0.7, 0.3, 0.9),
            canvas(),
        );
    }

    fn picture(renderer: &mut Renderer) {
        let mut pixels = Vec::new();
        for y in 0..16_u8 {
            for x in 0..8_u8 {
                pixels.extend_from_slice(&[x * 30, y * 15, 255 - x * y, 128 + y * 7]);
            }
        }
        renderer.draw_image(
            image::Image {
                handle: image::Handle::from_rgba(8, 16, pixels),
                filter_method: image::FilterMethod::Nearest,
                rotation: iced_core::Radians(0.0),
                border_radius: iced_core::border::Radius::default(),
                opacity: 1.0,
                snap: false,
            },
            block(3),
            canvas(),
        );
    }

    fn cached(renderer: &mut Renderer, cache: &TextureCache, at: Rectangle, opacity: f32) {
        renderer.draw_cached(
            cache,
            at,
            at,
            canvas(),
            Composite::new(FilterQuality::Bilinear).opacity(opacity),
        );
    }

    /// Which frame of the scene: all of it, only what lies under each
    /// block's luminate draw, or the gradients alone (their sources).
    #[derive(Clone, Copy, PartialEq)]
    enum Part {
        Full,
        Under,
        Gradients,
    }

    /// The scene, interleaved: block 0 a gradient then a composite over it
    /// in one layer; block 1 a composite then a gradient over it in the
    /// same layer; block 2 iced's text, then (a later layer) a composite over
    /// it; block 3 iced's image, then (a later layer) a gradient over it.
    fn scene(renderer: &mut Renderer, c1: &TextureCache, c2: &TextureCache, part: Part) {
        renderer.reset(canvas());
        if part == Part::Gradients {
            gradient(renderer, G2, block(1));
            gradient(renderer, G1, block(3));
            return;
        }
        gradient(renderer, G1, block(0));
        if part == Part::Full {
            cached(renderer, c1, block(0), 0.5);
        }
        cached(renderer, c2, block(1), 0.7);
        if part == Part::Full {
            gradient(renderer, G2, block(1));
        }
        renderer.with_layer(canvas(), text);
        renderer.with_layer(canvas(), picture);
        if part == Part::Full {
            renderer.with_layer(canvas(), |r| {
                cached(r, c1, block(2), 0.5);
                gradient(r, G1, block(3));
            });
        }
    }

    /// The presented texels in RGBA order, 8 bits, for an 8-bit target.
    fn rgba8(format: F, bytes: Vec<u8>) -> Vec<u8> {
        let mut bytes = bytes;
        if matches!(format, F::Bgra8Unorm | F::Bgra8UnormSrgb) {
            for texel in bytes.chunks_mut(4) {
                texel.swap(0, 2);
            }
        }
        bytes
    }

    /// One presentation of every part of the scene, on a renderer
    /// presenting to `format` (`uncopyable`: its surface treated as one
    /// without `COPY_SRC`).
    fn presented(format: F, uncopyable: bool, part: Part) -> Vec<u8> {
        // Keep this pre-canonical D70 reference independent of the new policy.
        iced_texture_cache::testing::legacy_frame_format(true);
        let mut renderer = headless(Some(format));
        iced_texture_cache::testing::legacy_frame_format(false);
        let c1 = TextureCache::new();
        let c2 = TextureCache::new();
        let side = Size::new(8, 16);
        let (one, two) = (T1.repeat(128), T2.repeat(128));
        assert!(write_texture_bytes(&mut renderer, &c1, side, &one));
        assert!(write_texture_bytes(&mut renderer, &c2, side, &two));
        scene(&mut renderer, &c1, &c2, part);
        let background = if part == Part::Gradients {
            Color::TRANSPARENT
        } else {
            Color::BLACK
        };
        force_uncopyable_surface(uncopyable);
        let shot = present_to(&mut renderer, CANVAS, 1.0, background, format);
        force_uncopyable_surface(false);
        shot.expect("presented")
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn canonical_frame_reuses_the_cache_engine() {
        use iced_texture_cache::testing::{gpu_engine_builds, legacy_frame_format};
        legacy_frame_format(true);
        let before = gpu_engine_builds();
        let legacy = headless(Some(F::Bgra8UnormSrgb));
        assert_eq!(gpu_engine_builds() - before, 2, "independent old policy");
        drop(legacy);
        legacy_frame_format(false);
        let before = gpu_engine_builds();
        let canonical = headless(Some(F::Bgra8UnormSrgb));
        assert_eq!(
            gpu_engine_builds() - before,
            1,
            "same format and AA share the engine"
        );
        drop(canonical);
    }

    #[cfg(feature = "canvas")]
    fn draw_stock_aa_layer(renderer: &mut Renderer, c2: &TextureCache, phase: f32) {
        use iced_graphics::geometry::Renderer as _;
        let clip = Rectangle::new(Point::new(0.375, 1.125), Size::new(30.25, 13.5));
        renderer.with_layer(clip, |renderer| {
            renderer.fill_quad(
                iced_core::renderer::Quad {
                    bounds: Rectangle::new(Point::new(2.25 + phase, 2.75), Size::new(9.5, 8.5)),
                    border: iced_core::Border {
                        color: Color::from_rgba(0.9, 0.2, 0.1, 3.0 / 255.0),
                        width: 0.75,
                        radius: 2.25.into(),
                    },
                    snap: false,
                    ..Default::default()
                },
                Color::from_rgba(0.2, 0.4, 0.8, 1.0 / 255.0),
            );
            let mut frame = iced::widget::canvas::Frame::new(&*renderer, canvas().size());
            let path = iced::widget::canvas::Path::new(|p| {
                p.move_to(Point::new(0.25 + phase, 14.25));
                p.line_to(Point::new(14.75 + phase, 0.125));
                p.line_to(Point::new(30.625, 13.375));
                p.close();
            });
            frame.fill(&path, Color::from_rgba(0.8, 0.1, 0.6, 0.43));
            renderer.draw_geometry(frame.into_geometry());
            cached(
                renderer,
                c2,
                Rectangle::new(Point::new(6.25, 4.5), Size::new(8.0, 8.0)),
                0.37,
            );
        });
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn canonical_frame_preserves_stock_aa_order_and_stores() {
        use iced_texture_cache::testing::{
            filter_runs, group_surface_records, legacy_frame_format, texture_count,
        };

        let _restore = RestoreExactBlend::new();
        composition_runs(true);
        #[cfg(feature = "tiny-skia")]
        exact_coverage(true);

        let draw = |legacy, format, uncopyable, background| {
            let _restore_draw = RestoreExactBlend::new();
            legacy_frame_format(legacy);
            let mut renderer = headless(Some(format));
            let c1 = TextureCache::new();
            let c2 = TextureCache::new();
            assert!(write_texture_bytes(
                &mut renderer,
                &c1,
                Size::new(8, 16),
                &T1.repeat(128)
            ));
            assert!(write_texture_bytes(
                &mut renderer,
                &c2,
                Size::new(8, 16),
                &T2.repeat(128)
            ));
            let stores = (group_surface_records(), filter_runs());
            let mut shots = Vec::new();
            let mut work = Vec::new();
            let before_present = presentation_counts().0;
            for phase in [0.0, 0.375, 0.0] {
                scene(&mut renderer, &c1, &c2, Part::Full);
                draw_stock_aa_layer(&mut renderer, &c2, phase);
                let before = blend_counts();
                force_uncopyable_surface(uncopyable);
                let bytes =
                    present_to(&mut renderer, CANVAS, 1.0, background, format).expect("presented");
                let after = blend_counts();
                work.push((
                    after.0 - before.0,
                    after.1 - before.1,
                    after.2 - before.2,
                    after.3 - before.3,
                ));
                shots.push(rgba8(format, bytes));
            }
            assert_ne!(shots[0], shots[1], "fractional motion remains observable");
            assert_eq!(shots[0], shots[2], "reset restores exact frame");
            assert_eq!(
                (group_surface_records(), filter_runs()),
                stores,
                "presentation creates no semantic stores"
            );
            (
                shots,
                work,
                texture_count(&renderer),
                presentation_counts().0 - before_present,
            )
        };
        for background in [Color::TRANSPARENT, Color::WHITE] {
            let old = draw(true, F::Bgra8UnormSrgb, false, background);
            assert_eq!(old.3, 0, "old copyable BGRA is direct");
            for (format, uncopyable) in [
                (F::Bgra8UnormSrgb, false),
                (F::Bgra8UnormSrgb, true),
                (F::Rgba8UnormSrgb, false),
            ] {
                let new = draw(false, format, uncopyable, background);
                assert_eq!(new.0, old.0, "{format:?} uncopyable={uncopyable}");
                assert_eq!(new.1, old.1, "ordered blend passes/copies are unchanged");
                assert_eq!(new.2, old.2, "no extra semantic textures");
                assert_eq!(new.3, if format == F::Bgra8UnormSrgb { 3 } else { 0 });
            }
        }
    }

    /// D70, the reference presentation (`Rgba8UnormSrgb`, copyable: the
    /// frame drawn straight in): every luminate draw lies over what was
    /// stored under it as the model says, in its draw order.
    fn check_exact(full: &[u8], under: &[u8], gradients: &[u8]) -> (usize, Vec<String>) {
        let mut checked = 0;
        let mut wrong = Vec::new();
        for y in 0..CANVAS.height {
            for x in 0..CANVAS.width {
                let k = x / 8;
                let source = match k {
                    0 | 2 => composite_source(T1, 0.5),
                    _ => stored_source(texel_at(gradients, CANVAS.width, x, y)),
                };
                let Some(want) = over(source, texel_at(under, CANVAS.width, x, y)) else {
                    continue;
                };
                checked += 1;
                let got = texel_at(full, CANVAS.width, x, y);
                if got != want {
                    wrong.push(format!("({x}, {y}) block {k}: {got:?}, model {want:?}"));
                }
            }
        }
        (checked, wrong)
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn interleaved_primitives_blend_exactly_in_order_on_every_surface() {
        let refused = blend_counts().3;
        let reference = |format, uncopyable| {
            [Part::Full, Part::Under, Part::Gradients]
                .map(|part| rgba8(format, presented(format, uncopyable, part)))
        };
        let [full, under, gradients] = reference(F::Rgba8UnormSrgb, false);
        // The scene draws: the text and the picture are there, the
        // gradients' sources are translucent.
        assert_ne!(
            texel_at(&under, CANVAS.width, 18, 8),
            texel_at(&under, CANVAS.width, 22, 2),
            "text"
        );
        let g = texel_at(&gradients, CANVAS.width, 12, 8);
        assert!(g[3] > 0 && g[3] < 255, "{g:?}");
        let (checked, wrong) = check_exact(&full, &under, &gradients);
        assert!(checked > 400, "{checked} of 512 pixels asserted");
        assert!(wrong.is_empty(), "{} wrong: {:#?}", wrong.len(), wrong);

        // Every other sRGB presentation, copyable or not, presents the same
        // bytes (no fallback anywhere: an offscreen frame, converted).
        let conversions = presentation_counts().0;
        for (format, uncopyable) in [
            (F::Rgba8UnormSrgb, true),
            (F::Bgra8UnormSrgb, false),
            (F::Bgra8UnormSrgb, true),
        ] {
            let [f, u, s] = reference(format, uncopyable);
            assert_eq!(f, full, "{format:?}, uncopyable {uncopyable}: the frame");
            assert_eq!(u, under, "{format:?}, uncopyable {uncopyable}: under");
            assert_eq!(
                s, gradients,
                "{format:?}, uncopyable {uncopyable}: gradients"
            );
        }
        assert_eq!(
            presentation_counts().0 - conversions,
            6,
            "the two uncopyable runs converted their three frames each"
        );

        // Non-sRGB presentations: the frame drawn in the cache format, the
        // same bytes, converted at presentation as iced's own pipelines write
        // into such a target: the exact linear value (the frame byte's
        // decode), stored by the target's own conversion. Vulkan's float to
        // unorm conversion returns "one of the two closest" values (round
        // to nearest recommended, not required): that is the contract held
        // here; how often the adapter took the farther one is printed.
        // This is an independent representation reference, not a tolerance
        // between equivalent rendering paths. The sRGB A/B paths above and
        // the canonical-frame A/B test compare every stored byte exactly.
        let mut farther = 0;
        let mut one_of_two = |got: u32, steps: f64, what: &str| {
            let (low, high) = (steps.floor(), steps.ceil());
            assert!(
                f64::from(got) == low || f64::from(got) == high,
                "{what}: {got} for {steps}"
            );
            if tie_distance(steps) >= MARGIN && f64::from(got) != steps.round() {
                farther += 1;
            }
        };
        for format in [F::Rgba8Unorm, F::Bgra8Unorm] {
            let got = rgba8(format, presented(format, false, Part::Full));
            for (i, (got, frame)) in got.chunks(4).zip(full.chunks(4)).enumerate() {
                for c in 0..3 {
                    let what = format!("{format:?} texel {i}");
                    one_of_two(u32::from(got[c]), linear(frame[c]) * 255.0, &what);
                }
                assert_eq!(got[3], frame[3], "{format:?} texel {i} alpha");
            }
        }
        let packed = presented(F::Rgb10a2Unorm, false, Part::Full);
        for (i, (word, frame)) in packed.chunks(4).zip(full.chunks(4)).enumerate() {
            let word = u32::from_le_bytes([word[0], word[1], word[2], word[3]]);
            for (shift, &byte) in [0, 10, 20].iter().zip(frame) {
                let what = format!("Rgb10a2 texel {i}");
                one_of_two((word >> shift) & 1023, linear(byte) * 1023.0, &what);
            }
            let what = format!("Rgb10a2 texel {i} alpha");
            one_of_two(word >> 30, f64::from(frame[3]) / 255.0 * 3.0, &what);
        }
        println!("unorm presentation: {farther} channels took the farther of the two closest");
        let float = presented(F::Rgba16Float, false, Part::Full);
        for (i, (half, frame)) in float.chunks(8).zip(full.chunks(4)).enumerate() {
            for c in 0..3 {
                let bits = u16::from_le_bytes([half[2 * c], half[2 * c + 1]]);
                let got = f16_value(bits);
                let want = linear(frame[c]);
                assert!(
                    is_nearest_f16(got, want),
                    "Rgba16Float texel {i} channel {c}: {got} for {want}"
                );
            }
        }
        assert_eq!(blend_counts().3, refused, "no draw was refused");
    }

    /// D69, on the GPU: a frame exactly as wide as the device's texture
    /// limit (wgpu's default limits, which the device is requested with:
    /// 8 192), at the fractional scale 1.25, with a composite, a gradient and
    /// a 3D context spanning it: wgpu validates every pass (a refused
    /// viewport is a validation error, which panics), and every one is
    /// drawn. Red with D66's quarter-pixel overhang (a viewport of
    /// `limit + ½`).
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn primitives_as_wide_as_the_texture_limit_draw() {
        let limit = wgpu::Limits::default().max_texture_dimension_2d;
        let size = Size::new(limit, 4);
        let scale = 1.25;
        let logical = Rectangle::with_size(Size::new(limit as f32 / scale, 4.0 / scale));
        let mut renderer = headless(None);
        let cache = TextureCache::new();
        let side = Size::new(64, 4);
        let texels = T1.repeat(256);
        assert!(write_texture_bytes(&mut renderer, &cache, side, &texels));
        let refused = blend_counts().3;
        for what in ["composite", "gradient", "context"] {
            let () = iced_texture_cache::TextureRenderer::begin_frame(
                &mut renderer,
                iced_texture_cache::FrameTarget::new(size, scale).expect("a target"),
            )
            .expect("begun");
            match what {
                "composite" => renderer.draw_cached(
                    &cache,
                    logical,
                    logical,
                    logical,
                    Composite::new(FilterQuality::Bilinear),
                ),
                "gradient" => gradient(&mut renderer, G1, logical),
                _ => {
                    let plane = iced_texture_cache::ContextPlane::new(
                        cache.clone(),
                        logical,
                        logical,
                        iced_texture_cache::iced_animate::transform::Matrix3d::IDENTITY,
                    );
                    renderer.draw_context(&[plane], logical);
                }
            }
            let shot = present_to(&mut renderer, size, scale, Color::BLACK, F::Rgba8UnormSrgb)
                .expect("presented");
            for x in [0, limit / 2, limit - 1] {
                let texel = texel_at(&shot, limit, x, 1);
                assert_ne!(texel, [0, 0, 0, 255], "{what}: column {x} drawn");
            }
        }
        assert_eq!(blend_counts().3, refused);
    }

    /// D70's cost, measured (asserts nothing): a 1024 × 768 frame of an
    /// opaque background and `n` full-frame translucent gradients (each now
    /// its own exact pass over a copy of the frame), presented straight
    /// (copyable) and through the offscreen frame (uncopyable): wall time
    /// per present (with the read-back, the same in both), and the exact
    /// blend's passes, copies and bytes, conversions and offscreen bytes.
    #[test]
    #[ignore = "measurement; needs a GPU adapter"]
    fn measure_presentation_cost() {
        let size = Size::new(1024, 768);
        let whole = Rectangle::with_size(Size::new(1024.0, 768.0));
        let colours = [
            Color::from_rgba(0.9, 0.2, 0.1, 0.3),
            Color::from_rgba(0.1, 0.8, 0.3, 0.4),
            Color::from_rgba(0.2, 0.3, 0.9, 0.5),
            Color::from_rgba(0.7, 0.7, 0.1, 0.35),
            Color::from_rgba(0.5, 0.1, 0.6, 0.45),
            Color::from_rgba(0.1, 0.6, 0.6, 0.3),
            Color::from_rgba(0.8, 0.4, 0.2, 0.55),
            Color::from_rgba(0.3, 0.3, 0.3, 0.25),
        ];
        let mut renderer = headless(None);
        for n in [0_usize, 8] {
            for uncopyable in [false, true] {
                let mut times = Vec::new();
                let mut counts = (0, 0, 0, 0);
                let mut presentation = (0, 0);
                for run in 0..4 {
                    renderer.reset(whole);
                    for colour in &colours[..n] {
                        gradient(&mut renderer, *colour, whole);
                    }
                    let before = blend_counts();
                    let presented_before = presentation_counts();
                    force_uncopyable_surface(uncopyable);
                    let start = std::time::Instant::now();
                    let _ = present_to(&mut renderer, size, 1.0, Color::WHITE, F::Rgba8UnormSrgb);
                    let elapsed = start.elapsed();
                    force_uncopyable_surface(false);
                    let after = blend_counts();
                    let presented_after = presentation_counts();
                    // The first run builds pipelines and the offscreen frame.
                    if run > 0 {
                        times.push(elapsed);
                    }
                    counts = (
                        after.0 - before.0,
                        after.1 - before.1,
                        after.2 - before.2,
                        after.3 - before.3,
                    );
                    presentation = (
                        presented_after.0 - presented_before.0,
                        presented_after.1 - presented_before.1,
                    );
                }
                println!(
                    "{n} gradients, uncopyable {uncopyable}: {times:?} per present; \
                     exact passes {}, copies {}, bytes copied {}, refused {}; \
                     conversions {}, offscreen bytes allocated (last run) {}",
                    counts.0, counts.1, counts.2, counts.3, presentation.0, presentation.1
                );
            }
        }
        let allocated = presentation_counts().1;
        println!("offscreen bytes allocated in all: {allocated}");
    }

    /// An `f16`'s value.
    fn f16_value(bits: u16) -> f64 {
        let exponent = i32::from((bits >> 10) & 31);
        let mantissa = f64::from(bits & 1023);
        let value = if exponent == 0 {
            mantissa * 2f64.powi(-24)
        } else {
            (1.0 + mantissa / 1024.0) * 2f64.powi(exponent - 15)
        };
        if bits & 0x8000 == 0 { value } else { -value }
    }

    /// Whether `got` is one of the two `f16` values closest to `want` (in
    /// `0..=1`): Vulkan's float conversion rounds either way.
    fn is_nearest_f16(got: f64, want: f64) -> bool {
        // The step of the binade `want` lies in (subnormals below 2^-14).
        let step = if want < 2f64.powi(-14) {
            2f64.powi(-24)
        } else {
            2f64.powi(want.log2().floor() as i32 - 10)
        };
        let low = (want / step).floor() * step;
        got == low || got == low + step
    }
}
