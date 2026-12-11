//! Analytic accuracy tests for decorative strokes across styles, caps,
//! orientations, scales, sub-pixel hairlines, end-clipping, overflow dash
//! arrays (>16 segments), far coordinates, steep waves, and degenerate inputs.

use iced::advanced::Renderer as _;
use iced::{Color, Point, Rectangle, Size, Transformation, Vector};
use iced_texture_cache::{
    Composite, DashPattern, DecorationCache, DecorationLayer, DecorationLine, DecorationPaint,
    DecorationRenderer, DecorationStyle, FilterQuality, FrameTarget, Renderer, StrokeCap,
    TextureCache, TextureRenderer, Wave, decoration,
};
use luminate_testkit::space::Space;
use luminate_testkit::tolerance::{
    GPU_VS_REFERENCE, ROUNDING, Tolerance, assert_close, assert_exact, pixel,
};

use super::{reference_rgba, render_paint, solid_bg_rgba};

/// Isotropic 1 px SDF coverage filter vs exact 2D pixel-box area on diagonal
/// straight edges, semicircular round caps, and round dots.
const SDF_CURVED_OR_DIAGONAL: Tolerance = Tolerance {
    levels: 18,
    outliers: 0,
    reason: "isotropic 1 px SDF filter vs exact 2D pixel-box area on diagonal edges and curved caps/dots",
};

/// Steep `Wavy` (`A / lambda = 1.0`) isotropic 1 px SDF vs exact 2D area.
const SDF_STEEP_WAVY: Tolerance = Tolerance {
    levels: 18,
    outliers: 0,
    reason: "isotropic 1 px SDF filter vs exact 2D pixel-box area on steep wavy curves (A/lambda = 1.0)",
};

/// Non-cusp pixels on wavy strokes (`<= 16` levels outside inner crest/trough
/// cusps where opposing wave limbs enter the same pixel).
const SDF_WAVY_BODY: Tolerance = Tolerance {
    levels: 16,
    outliers: 12,
    reason: "isotropic 1 px SDF filter vs exact 2D pixel-box area on wavy curves outside inner crest/trough cusps",
};

/// Upper bound on wavy inner crest/trough cusp pixels for moderate waves.
const SDF_WAVY_CUSP: Tolerance = Tolerance {
    levels: 32,
    outliers: 0,
    reason: "wavy crest/trough inner cusp pixels where half_t approaches 1/(A*omega^2)",
};

/// Upper bound on tight wavy inner crest/trough cusp pixels (`half_t > R_curv`).
const SDF_TIGHT_WAVY_CUSP: Tolerance = Tolerance {
    levels: 80,
    outliers: 0,
    reason: "single-sample SDF cusp underestimation at tight wave crest/trough interiors (half_t > R_curv)",
};

/// Non-pinch pixels on overlapping round dash caps (`gap < thickness`).
const SDF_OVERLAP_CAP_BODY: Tolerance = Tolerance {
    levels: 16,
    outliers: 20,
    reason: "isotropic 1 px SDF filter vs exact 2D area on round dash caps outside overlapping-cap pinch pixels",
};

/// Pinch pixels between two overlapping round dash caps (`max(c0, c1)` vs 2D union).
const SDF_OVERLAP_CAP_CUSP: Tolerance = Tolerance {
    levels: 68,
    outliers: 0,
    reason: "max(c_left, c_right) vs exact 2D union area at overlapping round dash cap cusps (gap < thickness)",
};

/// Compares `got` and `want` in `space`'s blending light units using `tol`.
///
/// For `Space::Encoded`, compares raw sRGB bytes directly via [`assert_close`].
/// For `Space::Linear`, maps RGB channels through the IEC 61966-2-1 decode to
/// linear light (`0..=255`) before comparing, so a 2–4% geometric coverage
/// difference between the single-sample 1 px SDF filter and exact 2D pixel-box
/// area is measured uniformly in linear coverage units rather than amplified
/// 6x by the sRGB transfer slope near dark ink (`R = 20/255`) over white.
#[track_caller]
fn assert_close_in_space(got: &[u8], want: &[u8], space: Space, tol: Tolerance, what: &str) {
    if space == Space::Encoded {
        assert_close(got, want, tol, what);
        return;
    }
    let to_linear_u8 = |buf: &[u8]| -> Vec<u8> {
        let mut out = Vec::with_capacity(buf.len());
        for px in buf.as_chunks::<4>().0 {
            for &ch in &px[..3] {
                let lin = space.of_encoded(f64::from(ch) / 255.0);
                out.push((lin.clamp(0.0, 1.0) * 255.0).round() as u8);
            }
            out.push(px[3]);
        }
        out
    };
    let got_lin = to_linear_u8(got);
    let want_lin = to_linear_u8(want);
    assert_close(&got_lin, &want_lin, tol, what);
}

/// Builds the full 5 styles × 3 caps × 3 orientations × 2 scales matrix and
/// verifies every rendered frame against the analytic `f64`-blended reference.
pub(super) fn assert_style_cap_orientation_scale_matrix(
    make_renderer: impl Fn() -> Renderer,
    label: &str,
) {
    let mut renderer = make_renderer();
    let space = Space::of(&renderer);
    let bg = Color::from_rgb8(245, 240, 232);
    let ink = Color::from_rgba(0.12, 0.32, 0.78, 0.9);
    let logical = Size::new(64.0_f32, 48.0_f32);

    let styles: [(&str, DecorationStyle); 5] = [
        ("solid", DecorationStyle::Solid),
        ("double", DecorationStyle::double_with_gap(3.0)),
        ("dotted", DecorationStyle::dotted_with_gap(4.0)),
        (
            "dashed",
            DecorationStyle::dashed_with_pattern(DashPattern::dashed(7.0, 4.0)),
        ),
        ("wavy", DecorationStyle::wavy_with(Wave::new(14.0, 4.0))),
    ];
    let caps: [(&str, StrokeCap); 3] = [
        ("butt", StrokeCap::Butt),
        ("round", StrokeCap::Round),
        ("square", StrokeCap::Square),
    ];
    let orientations: [(&str, Point, Point); 3] = [
        ("horizontal", Point::new(8.0, 24.0), Point::new(56.0, 24.0)),
        ("vertical", Point::new(32.0, 6.0), Point::new(32.0, 42.0)),
        ("diagonal", Point::new(8.0, 10.0), Point::new(56.0, 38.0)),
    ];

    for scale in [1.0_f32, 2.0_f32] {
        let physical = Size::new(
            (logical.width * scale) as u32,
            (logical.height * scale) as u32,
        );
        let empty = solid_bg_rgba(physical, bg);

        for (style_name, style) in &styles {
            for (cap_name, cap) in caps {
                for (orient_name, start, end) in orientations {
                    let line = DecorationLine::new(style.clone(), 2.5, ink).with_cap(cap);
                    let paint = DecorationPaint::new(line, start, end);
                    let cache = DecorationCache::new();
                    let got = render_paint(
                        &mut renderer,
                        &paint,
                        &cache,
                        physical,
                        scale,
                        Vector::ZERO,
                        bg,
                    );

                    // Dotted + Butt draws zero-length butt dashes -> zero ink.
                    if *style_name == "dotted" && cap == StrokeCap::Butt {
                        assert_exact(
                            &got,
                            &empty,
                            &format!(
                                "{label} dotted+butt ({orient_name}, scale={scale}) must paint nothing"
                            ),
                        );
                        continue;
                    }

                    let want = reference_rgba(&paint, physical, scale, Vector::ZERO, bg, space);
                    let ctx = format!(
                        "{label} {style_name}/{cap_name}/{orient_name} at scale={scale} ({space:?})"
                    );
                    if *style_name == "wavy" {
                        assert_close_in_space(&got, &want, space, SDF_WAVY_BODY, &ctx);
                        assert_close_in_space(&got, &want, space, SDF_WAVY_CUSP, &ctx);
                    } else if orient_name == "diagonal" || cap == StrokeCap::Round {
                        assert_close_in_space(&got, &want, space, SDF_CURVED_OR_DIAGONAL, &ctx);
                    } else {
                        // Axis-aligned rectangular strokes match the exact 2D area oracle
                        // to <= 1/255 on solid and <= 2/255 across all styles.
                        let tol = if *style_name == "solid" {
                            ROUNDING
                        } else {
                            GPU_VS_REFERENCE
                        };
                        assert_close(&got, &want, tol, &ctx);
                    }

                    // Non-degenerate cases must actually draw visible ink.
                    assert_ne!(
                        got, empty,
                        "{label} {style_name}/{cap_name}/{orient_name} at scale={scale} produced blank frame"
                    );
                }
            }
        }
    }
}

/// Verifies sub-pixel hairline energy conservation (`thickness = 0.5` and
/// `0.25`): peak coverage and cross-section integral both match `thickness`
/// with zero over-brightening.
pub(super) fn assert_hairline_energy_conservation(
    make_renderer: impl Fn() -> Renderer,
    label: &str,
) {
    let mut renderer = make_renderer();
    let space = Space::of(&renderer);
    let size = Size::new(48_u32, 32_u32);
    let bg = Color::WHITE;
    let black = Color::BLACK;

    for thickness in [0.5_f32, 0.25_f32] {
        // Test both pixel-centred (`16.5`, peaks on one row) and pixel-boundary
        // (`16.0`, splits energy evenly across rows 15 and 16).
        for (pos_label, y_pos) in [("centre", 16.5_f32), ("boundary", 16.0_f32)] {
            let line = DecorationLine::solid(thickness, black);
            let paint = DecorationPaint::horizontal(line, Point::new(4.0, y_pos), 40.0);
            let cache = DecorationCache::new();
            let got = render_paint(&mut renderer, &paint, &cache, size, 1.0, Vector::ZERO, bg);
            let want = reference_rgba(&paint, size, 1.0, Vector::ZERO, bg, space);

            assert_close(
                &got,
                &want,
                ROUNDING,
                &format!("{label} hairline t={thickness} ({pos_label}, {space:?})"),
            );

            // Sample vertical cross-section at x = 24 (well inside [4, 44]).
            let mut peak = 0.0_f64;
            let mut integral = 0.0_f64;
            for py in 12..=20 {
                let px = pixel(&got, size.width, 24, py);
                // Black over white in `space`: out = 1 - alpha -> alpha = 1 - out_in_space.
                let out_space = space.of_encoded(f64::from(px[0]) / 255.0);
                let alpha = (1.0 - out_space).clamp(0.0, 1.0);
                peak = peak.max(alpha);
                integral += alpha;
            }

            let t64 = f64::from(thickness);
            let expected_peak = if pos_label == "centre" {
                t64
            } else {
                0.5 * t64
            };
            assert!(
                (peak - expected_peak).abs() <= 0.03,
                "{label} hairline t={thickness} ({pos_label}, {space:?}): peak={peak:.4} expected ~{expected_peak:.4}"
            );
            assert!(
                (integral - t64).abs() <= 0.04,
                "{label} hairline t={thickness} ({pos_label}, {space:?}): integral={integral:.4} expected ~{t64:.4}"
            );
        }
    }
}

fn check_dotted_clip_ends(
    renderer: &mut Renderer,
    space: Space,
    size: Size<u32>,
    bg: Color,
    ink: Color,
    label: &str,
) {
    let start = Point::new(16.0, 24.0);
    let width = 60.0;
    let t = 6.0;
    let unclipped = DecorationPaint::horizontal(
        DecorationLine::dotted(t, ink)
            .with_style(DecorationStyle::dotted_with_gap(6.0))
            .with_clip_ends(false),
        start,
        width,
    );
    let clipped = DecorationPaint::horizontal(
        DecorationLine::dotted(t, ink)
            .with_style(DecorationStyle::dotted_with_gap(6.0).with_offset(0.0))
            .with_clip_ends(true),
        start,
        width,
    );
    let cache = DecorationCache::new();
    let got_unclipped = render_paint(renderer, &unclipped, &cache, size, 1.0, Vector::ZERO, bg);
    let want_unclipped = reference_rgba(&unclipped, size, 1.0, Vector::ZERO, bg, space);
    assert_close_in_space(
        &got_unclipped,
        &want_unclipped,
        space,
        SDF_CURVED_OR_DIAGONAL,
        &format!("{label} dotted clip_ends=false"),
    );

    let got_clipped = render_paint(renderer, &clipped, &cache, size, 1.0, Vector::ZERO, bg);
    let want_clipped = reference_rgba(&clipped, size, 1.0, Vector::ZERO, bg, space);
    assert_close_in_space(
        &got_clipped,
        &want_clipped,
        space,
        SDF_CURVED_OR_DIAGONAL,
        &format!("{label} dotted clip_ends=true"),
    );

    assert_eq!(
        pixel(&got_unclipped, size.width, 14, 24),
        [255, 255, 255, 255]
    );
    assert_eq!(
        pixel(&got_clipped, size.width, 14, 24),
        [255, 255, 255, 255]
    );
    assert!(
        pixel(&got_clipped, size.width, 16, 24)[0] < pixel(&got_unclipped, size.width, 16, 24)[0],
        "{label}: periodic clipped dot should be denser at start.x=16 than edge-flush dot"
    );

    let scrolled = DecorationPaint::horizontal(
        DecorationLine::dotted(t, ink)
            .with_style(DecorationStyle::dotted_with_gap(6.0).with_offset(3.5))
            .with_clip_ends(true),
        start,
        width,
    );
    let got_scrolled = render_paint(renderer, &scrolled, &cache, size, 1.0, Vector::ZERO, bg);
    let want_scrolled = reference_rgba(&scrolled, size, 1.0, Vector::ZERO, bg, space);
    assert_close_in_space(
        &got_scrolled,
        &want_scrolled,
        space,
        SDF_CURVED_OR_DIAGONAL,
        &format!("{label} dotted clip_ends=true scrolled offset"),
    );
    assert_ne!(got_clipped, got_scrolled);
}

/// Verifies `clip_ends: true` vs `false` across `Dotted` (edge-flush vs
/// periodic clipped dots), `Wavy` (partial trailing wave with scrolling
/// `phase`), and `Dashed` (scrolling `offset`).
pub(super) fn assert_clip_ends_behaviour(make_renderer: impl Fn() -> Renderer, label: &str) {
    let mut renderer = make_renderer();
    let space = Space::of(&renderer);
    let size = Size::new(96_u32, 48_u32);
    let bg = Color::WHITE;
    let ink = Color::from_rgb8(20, 40, 180);

    check_dotted_clip_ends(&mut renderer, space, size, bg, ink, label);

    // 2. Wavy: partial trailing wave with scrolling phase, clip_ends = false vs true.
    for phase in [0.17_f32, 0.43_f32, 0.78_f32] {
        for clip_ends in [false, true] {
            for cap in [StrokeCap::Round, StrokeCap::Butt, StrokeCap::Square] {
                let line = DecorationLine::wavy(4.0, ink)
                    .with_style(DecorationStyle::wavy_with(
                        Wave::new(15.0, 6.0).with_phase(phase),
                    ))
                    .with_cap(cap)
                    .with_clip_ends(clip_ends);
                let paint = DecorationPaint::horizontal(line, Point::new(18.0, 24.0), 57.0);
                let cache = DecorationCache::new();
                let got = render_paint(&mut renderer, &paint, &cache, size, 1.0, Vector::ZERO, bg);
                let want = reference_rgba(&paint, size, 1.0, Vector::ZERO, bg, space);
                let ctx = format!("{label} wavy phase={phase} clip_ends={clip_ends} cap={cap:?}");
                assert_close_in_space(&got, &want, space, SDF_WAVY_BODY, &ctx);
                assert_close_in_space(&got, &want, space, SDF_TIGHT_WAVY_CUSP, &ctx);
                if clip_ends {
                    for py in 0..size.height {
                        assert_eq!(
                            pixel(&got, size.width, 16, py),
                            [255, 255, 255, 255],
                            "{label} wavy clip_ends=true leaked left at y={py}"
                        );
                        assert_eq!(
                            pixel(&got, size.width, 76, py),
                            [255, 255, 255, 255],
                            "{label} wavy clip_ends=true leaked right at y={py}"
                        );
                    }
                }
            }
        }
    }

    // 3. Dashed: scrolling offset (including negative), clip_ends = false vs true.
    for offset in [0.0_f32, 3.5_f32, 9.25_f32, -4.0_f32] {
        for clip_ends in [false, true] {
            let line = DecorationLine::dashed(4.0, ink)
                .with_style(
                    DecorationStyle::dashed_with_pattern(DashPattern::dashed(10.0, 6.0))
                        .with_offset(offset),
                )
                .with_cap(StrokeCap::Round)
                .with_clip_ends(clip_ends);
            let paint = DecorationPaint::horizontal(line, Point::new(16.0, 24.0), 62.0);
            let cache = DecorationCache::new();
            let got = render_paint(&mut renderer, &paint, &cache, size, 1.0, Vector::ZERO, bg);
            let want = reference_rgba(&paint, size, 1.0, Vector::ZERO, bg, space);
            assert_close_in_space(
                &got,
                &want,
                space,
                SDF_CURVED_OR_DIAGONAL,
                &format!("{label} dashed offset={offset} clip_ends={clip_ends}"),
            );
            if clip_ends {
                assert_eq!(pixel(&got, size.width, 14, 24), [255, 255, 255, 255]);
                assert_eq!(pixel(&got, size.width, 79, 24), [255, 255, 255, 255]);
            }
        }
    }
}

/// Verifies overflow dash arrays exceeding 16 segments (`ext_dash` path on both
/// `tiny-skia` and `wgpu` uploaded strip tiles), including odd-length doubling
/// (`11 -> 22 > 16`) and cache reuse across frames.
pub(super) fn assert_ext_dash_over_16_segments(make_renderer: impl Fn() -> Renderer, label: &str) {
    let mut renderer = make_renderer();
    let space = Space::of(&renderer);
    let size = Size::new(128_u32, 32_u32);
    let bg = Color::from_rgb8(248, 246, 240);
    let ink = Color::from_rgba(0.75, 0.15, 0.25, 0.9);

    let even_20 = DashPattern::new([
        3.0, 2.0, 5.0, 2.0, 2.0, 3.0, 4.0, 2.0, 6.0, 2.0, 1.5, 2.5, 3.5, 2.0, 4.5, 2.0, 2.5, 2.5,
        5.0, 3.0,
    ]);
    // 11 entries -> doubled to 22 (> 16).
    let odd_11 = DashPattern::new([4.0, 2.0, 2.0, 3.0, 5.0, 2.0, 3.0, 2.0, 1.5, 2.5, 6.0]);

    for (pat_name, pattern) in [("even_20", even_20), ("odd_11_doubled_22", odd_11)] {
        for (cap, clip_ends) in [(StrokeCap::Butt, false), (StrokeCap::Round, true)] {
            let line = DecorationLine::dashed(3.0, ink)
                .with_style(DecorationStyle::dashed_with_pattern(pattern.clone()).with_offset(4.25))
                .with_cap(cap)
                .with_clip_ends(clip_ends);
            let paint = DecorationPaint::horizontal(line, Point::new(8.0, 16.0), 112.0);
            let cache = DecorationCache::new();

            let first = render_paint(&mut renderer, &paint, &cache, size, 1.0, Vector::ZERO, bg);
            let want = reference_rgba(&paint, size, 1.0, Vector::ZERO, bg, space);
            let ctx = format!("{label} ext_dash {pat_name} cap={cap:?} clip_ends={clip_ends}");
            if cap == StrokeCap::Round {
                assert_close_in_space(&first, &want, space, SDF_OVERLAP_CAP_BODY, &ctx);
                assert_close_in_space(&first, &want, space, SDF_OVERLAP_CAP_CUSP, &ctx);
            } else {
                assert_close(&first, &want, GPU_VS_REFERENCE, &ctx);
            }

            // Second frame reuses retained ext_dash cache and must be byte-identical.
            let second = render_paint(&mut renderer, &paint, &cache, size, 1.0, Vector::ZERO, bg);
            assert_exact(
                &second,
                &first,
                &format!("{label} ext_dash {pat_name} second frame cache reuse"),
            );
        }
    }
}

fn assert_far_ref_match(name: &str, got: &[u8], want: &[u8], space: Space, ctx: &str) {
    match name {
        "dashed" => assert_close(got, want, GPU_VS_REFERENCE, ctx),
        "dotted" => assert_close_in_space(got, want, space, SDF_CURVED_OR_DIAGONAL, ctx),
        _ => {
            assert_close_in_space(got, want, space, SDF_WAVY_BODY, ctx);
            assert_close_in_space(got, want, space, SDF_WAVY_CUSP, ctx);
        }
    }
}

/// Verifies zero `f32` precision collapse at far scrolled coordinates
/// (`33_554_436.0` at `scale = 1.5`): both direct `DecorationPaint::rasterize`
/// and renderer draws match near-origin controls and the analytic reference.
pub(super) fn assert_far_coordinate_precision(make_renderer: impl Fn() -> Renderer, label: &str) {
    let mut renderer = make_renderer();
    let space = Space::of(&renderer);
    let logical = Size::new(80.0_f32, 32.0_f32);
    let scale = 1.5_f32;
    let physical = Size::new(
        (logical.width * scale) as u32,
        (logical.height * scale) as u32,
    );
    let bg = Color::WHITE;
    let ink = Color::from_rgb8(20, 90, 180);

    // 33_554_436.0 = 2^25 + 4 (exact in f32); shift = 33_554_428.0 = 2^25 - 4
    // (exact in f32), so `start.x - shift = 8.0` and `end.x - shift = 72.0`
    // are exact in f32 AND their `scale = 1.5` device coordinates exceed 2^25
    // where f32 has ULP = 4.0 (so any f32 rounding in offset or phase causes
    // immediate visible shift or pattern collapse).
    let base_x = 33_554_436.0_f32;
    let shift = 33_554_428.0_f32;
    let local_start_x = base_x - shift; // 8.0
    let len = 64.0_f32;

    let cases: [(&str, DecorationLine); 3] = [
        (
            "wavy",
            DecorationLine::wavy(2.5, ink).with_style(DecorationStyle::wavy_with(
                Wave::new(12.0, 4.5).with_phase(0.2),
            )),
        ),
        (
            "dashed",
            DecorationLine::dashed(3.0, ink).with_style(
                DecorationStyle::dashed_with_pattern(DashPattern::dashed(8.0, 5.0))
                    .with_offset(2.0),
            ),
        ),
        (
            "dotted",
            DecorationLine::dotted(4.0, ink).with_style(DecorationStyle::dotted_with_gap(4.0)),
        ),
    ];

    for (name, line) in cases {
        let far_paint = DecorationPaint::horizontal(line.clone(), Point::new(base_x, 16.0), len);
        let near_paint =
            DecorationPaint::horizontal(line.clone(), Point::new(local_start_x, 16.0), len);

        // 1. Direct `DecorationPaint::rasterize` at far coordinates matches near origin.
        let far_bounds = Rectangle::new(Point::new(shift, 0.0), logical);
        let near_bounds = Rectangle::new(Point::ORIGIN, logical);
        let (far_sz, far_rast) = far_paint
            .rasterize(far_bounds, scale)
            .expect("far rasterize");
        let (near_sz, near_rast) = near_paint
            .rasterize(near_bounds, scale)
            .expect("near rasterize");
        assert_eq!(far_sz, near_sz);
        assert_close(
            &far_rast,
            &near_rast,
            ROUNDING,
            &format!("{label} far rasterize ({name}) vs near origin at 33_554_436 @ 1.5x"),
        );

        // 2. Renderer draw scrolled into view via `with_translation(-shift, 0)`
        //    matches both the analytic reference AND the near-origin render!
        let cache_far = DecorationCache::new();
        let cache_near = DecorationCache::new();
        let far_shot = render_paint(
            &mut renderer,
            &far_paint,
            &cache_far,
            physical,
            scale,
            Vector::new(-shift, 0.0),
            bg,
        );
        let near_shot = render_paint(
            &mut renderer,
            &near_paint,
            &cache_near,
            physical,
            scale,
            Vector::ZERO,
            bg,
        );
        let want = reference_rgba(
            &far_paint,
            physical,
            scale,
            Vector::new(-shift, 0.0),
            bg,
            space,
        );
        let ref_ctx =
            format!("{label} far render ({name}) vs geometric reference at 33_554_436 @ 1.5x");
        assert_far_ref_match(name, &far_shot, &want, space, &ref_ctx);
        assert_close(
            &far_shot,
            &near_shot,
            GPU_VS_REFERENCE,
            &format!("{label} far render ({name}) vs near origin at 33_554_436 @ 1.5x"),
        );
    }
}

/// Verifies steep `Wavy` (`amplitude / wavelength = 1.0`, so `Aω² = (2π)² / λ > 1`)
/// renders smooth continuous crests and troughs matching the analytic reference.
pub(super) fn assert_steep_wavy(make_renderer: impl Fn() -> Renderer, label: &str) {
    let mut renderer = make_renderer();
    let space = Space::of(&renderer);
    let size = Size::new(96_u32, 64_u32);
    let bg = Color::WHITE;
    let ink = Color::from_rgb8(180, 20, 40);

    // amplitude / wavelength = 1.0:
    // - λ = 12, A = 12 => Aω² = 12 * (2π/12)² ≈ 3.29 > 1
    // - λ = 8,  A = 8  => Aω² = 8  * (2π/8)²  ≈ 4.93 > 1
    for (lambda, amp) in [(12.0_f32, 12.0_f32), (8.0_f32, 8.0_f32)] {
        for (cap, clip_ends) in [
            (StrokeCap::Round, false),
            (StrokeCap::Butt, false),
            (StrokeCap::Square, false),
            (StrokeCap::Round, true),
        ] {
            let line = DecorationLine::wavy(2.5, ink)
                .with_style(DecorationStyle::wavy_with(Wave::new(lambda, amp)))
                .with_cap(cap)
                .with_clip_ends(clip_ends);
            let paint = DecorationPaint::horizontal(line, Point::new(12.0, 32.0), 72.0);
            let cache = DecorationCache::new();
            let got = render_paint(&mut renderer, &paint, &cache, size, 1.0, Vector::ZERO, bg);
            let want = reference_rgba(&paint, size, 1.0, Vector::ZERO, bg, space);

            assert_close_in_space(
                &got,
                &want,
                space,
                SDF_STEEP_WAVY,
                &format!("{label} steep wavy λ={lambda} A={amp} cap={cap:?} clip_ends={clip_ends}"),
            );

            // Check continuity across every pixel column inside [16, 80]: every
            // column must contain inked pixels (no broken/dropped crest or limb).
            for px in 16..80 {
                let col_has_ink = (8..56).any(|py| pixel(&got, size.width, px, py)[2] < 200);
                assert!(
                    col_has_ink,
                    "{label} steep wavy λ={lambda} A={amp} cap={cap:?} had discontinuity at x={px}"
                );
            }
            // Specifically check first crest (x = 12 + λ/4, y = 32 + A) and first
            // trough (x = 12 + 3λ/4, y = 32 - A) are solidly inked.
            let crest_x = (12.0 + 0.25 * lambda).round() as u32;
            let crest_y = (32.0 + amp).round() as u32;
            let trough_x = (12.0 + 0.75 * lambda).round() as u32;
            let trough_y = (32.0 - amp).round() as u32;
            assert!(
                pixel(&got, size.width, crest_x, crest_y)[2] < 120,
                "{label} steep wavy λ={lambda} missing crest ink at ({crest_x}, {crest_y})"
            );
            assert!(
                pixel(&got, size.width, trough_x, trough_y)[2] < 120,
                "{label} steep wavy λ={lambda} missing trough ink at ({trough_x}, {trough_y})"
            );
        }
    }
}

fn invisible_degenerate_cases(ink: Color) -> Vec<(&'static str, DecorationPaint)> {
    let origin = Point::new(4.0, 16.0);
    vec![
        (
            "thickness=0",
            DecorationPaint::horizontal(DecorationLine::solid(0.0, ink), origin, 40.0),
        ),
        (
            "thickness=-2",
            DecorationPaint::horizontal(DecorationLine::solid(-2.0, ink), origin, 40.0),
        ),
        (
            "thickness=NaN",
            DecorationPaint::horizontal(DecorationLine::solid(f32::NAN, ink), origin, 40.0),
        ),
        (
            "thickness=inf",
            DecorationPaint::horizontal(DecorationLine::solid(f32::INFINITY, ink), origin, 40.0),
        ),
        (
            "opacity=0",
            DecorationPaint::horizontal(DecorationLine::solid(3.0, ink), origin, 40.0)
                .with_opacity(0.0),
        ),
        (
            "opacity=NaN",
            DecorationPaint::horizontal(DecorationLine::solid(3.0, ink), origin, 40.0)
                .with_opacity(f32::NAN),
        ),
        (
            "start==end",
            DecorationPaint::new(
                DecorationLine::wavy(3.0, ink),
                Point::new(20.0, 16.0),
                Point::new(20.0, 16.0),
            ),
        ),
        (
            "NaN endpoints",
            DecorationPaint::new(
                DecorationLine::solid(3.0, ink),
                Point::new(f32::NAN, 16.0),
                Point::new(40.0, 16.0),
            ),
        ),
        (
            "inf endpoints",
            DecorationPaint::new(
                DecorationLine::dashed(3.0, ink),
                Point::new(4.0, f32::NEG_INFINITY),
                Point::new(f32::INFINITY, 16.0),
            ),
        ),
    ]
}

/// Verifies degenerate inputs never panic and render cleanly (invisible inputs
/// leave pure background; zero-amplitude/zero-wavelength wavy degrades to a
/// solid line).
pub(super) fn assert_degenerate_inputs_no_panic(make_renderer: impl Fn() -> Renderer, label: &str) {
    let mut renderer = make_renderer();
    let space = Space::of(&renderer);
    let size = Size::new(48_u32, 32_u32);
    let bg = Color::WHITE;
    let empty = solid_bg_rgba(size, bg);
    let ink = Color::from_rgb8(20, 20, 20);
    let cache = DecorationCache::new();

    for (name, paint) in invisible_degenerate_cases(ink) {
        let got = render_paint(&mut renderer, &paint, &cache, size, 1.0, Vector::ZERO, bg);
        assert_exact(
            &got,
            &empty,
            &format!("{label} degenerate ({name}) must render pure background"),
        );
    }

    // Zero amplitude or zero wavelength on Wavy must not panic and degrades cleanly
    // to a solid line matching the analytic reference.
    for (name, wave) in [
        ("amplitude=0", Wave::new(12.0, 0.0)),
        ("wavelength=0", Wave::new(0.0, 4.0)),
        ("phase=NaN", Wave::new(12.0, 4.0).with_phase(f32::NAN)),
    ] {
        let line = DecorationLine::wavy(3.0, ink).with_style(DecorationStyle::wavy_with(wave));
        let paint = DecorationPaint::horizontal(line, Point::new(6.0, 16.0), 36.0);
        let got = render_paint(&mut renderer, &paint, &cache, size, 1.0, Vector::ZERO, bg);
        let want = reference_rgba(&paint, size, 1.0, Vector::ZERO, bg, space);
        assert_close_in_space(
            &got,
            &want,
            space,
            SDF_CURVED_OR_DIAGONAL,
            &format!("{label} wavy degenerate ({name})"),
        );
        assert_ne!(got, empty, "{label} wavy ({name}) should still draw a line");
    }
}

fn adversarial_sdf_cases(ink: Color) -> Vec<(&'static str, DecorationPaint)> {
    let h = |line, x, len| DecorationPaint::horizontal(line, Point::new(x, 32.0), len);
    let thick_wave = DecorationStyle::wavy_with(Wave::new(6.0, 6.0));
    let wavy = |cap| {
        DecorationLine::wavy(10.0, ink)
            .with_style(thick_wave.clone())
            .with_cap(cap)
    };
    let short_dash = DecorationStyle::dashed_with_pattern(DashPattern::dashed(1.5, 1.5));
    let dashed = |t, style, cap| {
        DecorationLine::dashed(t, ink)
            .with_style(style)
            .with_cap(cap)
    };
    let dotted_off = DecorationStyle::dotted_with_gap(4.0).with_offset(3.0);
    let dotted = |cap| {
        DecorationLine::dotted(8.0, ink)
            .with_style(dotted_off.clone())
            .with_cap(cap)
    };

    vec![
        // D1: half_t = 5 > lambda / 2 = 3 (lambda = 6, amp = 6)
        (
            "D1 wavy thick short-lambda round",
            h(wavy(StrokeCap::Round), 16.0, 64.0),
        ),
        (
            "D1 wavy thick short-lambda clip_ends",
            h(wavy(StrokeCap::Round).with_clip_ends(true), 16.0, 64.0),
        ),
        // D2: Butt collapsed window + 1e-6 ultra-short wavy segment
        (
            "D2 wavy butt collapsed window",
            h(wavy(StrokeCap::Butt), 16.0, 63.0),
        ),
        (
            "D2 wavy butt 1e-6 short segment",
            h(
                DecorationLine::wavy(8.0, ink)
                    .with_style(DecorationStyle::wavy_with(Wave::new(10.0, 6.0)))
                    .with_cap(StrokeCap::Butt),
                48.0,
                1e-6,
            ),
        ),
        // D3: Square cap corner when interior curve is closer than endpoint
        (
            "D3 wavy square cap corner",
            h(wavy(StrokeCap::Square), 16.0, 64.0),
        ),
        // D4: half_t = 6, period = 3 (Round / Square) + period = 0.2 / 0.4 (Butt)
        (
            "D4 dashed thick short-period round",
            h(
                dashed(12.0, short_dash.clone(), StrokeCap::Round),
                16.0,
                64.0,
            ),
        ),
        (
            "D4 dashed thick short-period square",
            h(dashed(12.0, short_dash, StrokeCap::Square), 16.0, 64.0),
        ),
        (
            "D4 dashed sub-quarter-px period butt",
            h(
                dashed(
                    4.0,
                    DecorationStyle::dashed_with_pattern(DashPattern::dashed(0.1, 0.1)),
                    StrokeCap::Butt,
                ),
                16.0,
                64.0,
            ),
        ),
        (
            "D4 dashed multi-cycle period=0.4 butt",
            h(
                dashed(
                    4.0,
                    DecorationStyle::dashed_with_pattern(DashPattern::dashed(0.2, 0.2)),
                    StrokeCap::Butt,
                ),
                16.0,
                64.0,
            ),
        ),
        // D8: Dotted len == thickness with non-zero offset
        (
            "D8 dotted len==thickness non-zero offset round",
            h(dotted(StrokeCap::Round), 40.0, 8.0),
        ),
        (
            "D8 dotted len==thickness non-zero offset square",
            h(dotted(StrokeCap::Square), 40.0, 8.0),
        ),
    ]
}

/// Verifies GPU-vs-CPU parity on the adversarial D1, D2, D3, D4, and D8 edge
/// cases (thick short-wavelength wavy, butt-capped and ultra-short wavy, square
/// wavy cap corners with closer interior curves, thick short-period dashed with
/// round/square and sub-0.25-period butt dashes, and `len == thickness` dotted
/// with non-zero offset).
pub(super) fn assert_adversarial_sdf_parity(make_renderer: impl Fn() -> Renderer, label: &str) {
    let mut renderer = make_renderer();
    let space = Space::of(&renderer);
    let size = Size::new(96_u32, 64_u32);
    let bg = Color::WHITE;
    let ink = Color::from_rgba(0.15, 0.25, 0.85, 0.95);
    let cases = adversarial_sdf_cases(ink);

    #[cfg(feature = "tiny-skia")]
    let mut cpu_renderer =
        (label != "tiny-skia" && space == Space::Encoded).then(luminate_testkit::gpu::tiny_skia);

    for (name, paint) in cases {
        let cache = DecorationCache::new();
        let got = render_paint(&mut renderer, &paint, &cache, size, 1.0, Vector::ZERO, bg);
        let want = reference_rgba(&paint, size, 1.0, Vector::ZERO, bg, space);
        let ctx = format!("{label} {name} ({space:?})");
        match name {
            "D4 dashed thick short-period square"
            | "D4 dashed sub-quarter-px period butt"
            | "D4 dashed multi-cycle period=0.4 butt"
            | "D8 dotted len==thickness non-zero offset square"
            | "D2 wavy butt 1e-6 short segment" => {
                assert_close(&got, &want, GPU_VS_REFERENCE, &ctx);
            }
            "D4 dashed thick short-period round"
            | "D8 dotted len==thickness non-zero offset round" => {
                assert_close_in_space(&got, &want, space, SDF_CURVED_OR_DIAGONAL, &ctx);
            }
            "D1 wavy thick short-lambda round" | "D1 wavy thick short-lambda clip_ends" => {
                assert_close_in_space(
                    &got,
                    &want,
                    space,
                    Tolerance {
                        levels: 22,
                        outliers: 0,
                        reason: "isotropic 1 px SDF filter vs exact 2D area on thick short-wavelength wavy stroke",
                    },
                    &ctx,
                );
            }
            "D3 wavy square cap corner" => {
                assert_close_in_space(
                    &got,
                    &want,
                    space,
                    Tolerance {
                        levels: 22,
                        outliers: 24,
                        reason: "isotropic 1 px SDF filter vs exact 2D area on thick wavy stroke with square cap",
                    },
                    &ctx,
                );
                assert_close_in_space(
                    &got,
                    &want,
                    space,
                    Tolerance {
                        levels: 60,
                        outliers: 0,
                        reason: "max(curve_cov, cap_cov) vs exact 2D union at concave square-cap/trough notch",
                    },
                    &ctx,
                );
            }
            "D2 wavy butt collapsed window" => {
                assert_close_in_space(
                    &got,
                    &want,
                    space,
                    Tolerance {
                        levels: 22,
                        outliers: 56,
                        reason: "single-closest-point SDF endpoint butt-clipping diverges from swept-normal union on ~26 self-overlapping pixels when half_t (5) > lambda/2 (3); >99% of pixels match within 22 levels",
                    },
                    &ctx,
                );
            }
            _ => assert_close(&got, &want, GPU_VS_REFERENCE, &ctx),
        }
        #[cfg(feature = "tiny-skia")]
        if let Some(cpu) = &mut cpu_renderer {
            let cpu_cache = DecorationCache::new();
            let cpu_got = render_paint(cpu, &paint, &cpu_cache, size, 1.0, Vector::ZERO, bg);
            assert_close(
                &got,
                &cpu_got,
                GPU_VS_REFERENCE,
                &format!("{label} vs tiny-skia {name} ({space:?})"),
            );
        }
    }
}

/// Verifies T2: `Rectangle::INFINITE` visibility clips work identically to
/// unbounded paints across `DecorationPaint::rasterize`, `DecorationLayer::draw`,
/// analytic strokes, and `ext_dash` overflow strokes.
pub(super) fn assert_infinite_visible_clip(make_renderer: impl Fn() -> Renderer, label: &str) {
    use iced::advanced::layout::{Layout, Node};
    use iced::advanced::renderer as iced_renderer;
    use iced::advanced::widget::Tree;
    use iced::mouse;

    let mut renderer = make_renderer();
    let space = Space::of(&renderer);
    let size = Size::new(64_u32, 32_u32);
    let bg = Color::WHITE;
    let empty = solid_bg_rgba(size, bg);
    let ink = Color::from_rgb8(20, 80, 200);

    let ext_pattern = DashPattern::new([
        3.0, 2.0, 4.0, 2.0, 2.0, 2.0, 5.0, 2.0, 3.0, 2.0, 4.0, 2.0, 2.0, 2.0, 3.0, 2.0, 4.0, 2.0,
    ]);
    let solid_paint =
        DecorationPaint::horizontal(DecorationLine::solid(6.0, ink), Point::new(6.0, 16.0), 52.0);
    let ext_paint = DecorationPaint::horizontal(
        DecorationLine::dashed(6.0, ink)
            .with_style(DecorationStyle::dashed_with_pattern(ext_pattern)),
        Point::new(6.0, 16.0),
        52.0,
    );

    let bounds = Rectangle::with_size(Size::new(64.0, 32.0));
    let (sz_base, px_base) = solid_paint.rasterize(bounds, 1.0).expect("base rasterize");
    let (sz_inf, px_inf) = solid_paint
        .clone()
        .with_visible(Rectangle::INFINITE)
        .rasterize(bounds, 1.0)
        .expect("T2: rasterize with Rectangle::INFINITE must not return None");
    assert_eq!(sz_inf, sz_base);
    assert_exact(
        &px_inf,
        &px_base,
        &format!("{label} T2 rasterize with Rectangle::INFINITE"),
    );

    for (kind, paint) in [("analytic", &solid_paint), ("ext_dash", &ext_paint)] {
        let cache = DecorationCache::new();
        let expected = reference_rgba(paint, size, 1.0, Vector::ZERO, bg, space);
        let inf_paint = paint.clone().with_visible(Rectangle::INFINITE);
        let got = render_paint(
            &mut renderer,
            &inf_paint,
            &cache,
            size,
            1.0,
            Vector::ZERO,
            bg,
        );
        assert_close(
            &got,
            &expected,
            GPU_VS_REFERENCE,
            &format!("{label} T2 {kind} with_visible(Rectangle::INFINITE)"),
        );
        assert_ne!(
            got, empty,
            "{label} T2 {kind} with_visible(Rectangle::INFINITE) drew blank"
        );
    }

    // `DecorationLayer::draw` with `viewport = &Rectangle::INFINITE`.
    let layer = decoration(DecorationLine::solid(6.0, ink))
        .width(52.0)
        .height(12.0);
    let tree = Tree::new(&layer as &dyn iced::advanced::Widget<(), iced::Theme, Renderer>);
    let node = Node::new(Size::new(52.0, 12.0)).move_to(Point::new(6.0, 10.0));
    let target = FrameTarget::new(size, 1.0).expect("valid target");
    renderer.begin_frame(target).expect("begin_frame");
    <DecorationLayer as iced::advanced::Widget<(), iced::Theme, Renderer>>::draw(
        &layer,
        &tree,
        &mut renderer,
        &iced::Theme::Light,
        &iced_renderer::Style {
            text_color: Color::BLACK,
        },
        Layout::new(&node),
        mouse::Cursor::Unavailable,
        &Rectangle::INFINITE,
    );
    let layer_shot = renderer.screenshot_frame(target, bg).expect("screenshot");
    let layer_expected = reference_rgba(&solid_paint, size, 1.0, Vector::ZERO, bg, space);
    assert_close(
        &layer_shot,
        &layer_expected,
        GPU_VS_REFERENCE,
        &format!("{label} T2 DecorationLayer::draw with Rectangle::INFINITE"),
    );
}

/// Verifies T3: zero-width and negative-width fractional `visible` clips draw
/// 0 pixels across `rasterize`, analytic strokes, and `ext_dash` strokes.
pub(super) fn assert_empty_fractional_visible_clips(
    make_renderer: impl Fn() -> Renderer,
    label: &str,
) {
    let mut renderer = make_renderer();
    let size = Size::new(64_u32, 32_u32);
    let bg = Color::WHITE;
    let empty = solid_bg_rgba(size, bg);
    let ink = Color::from_rgb8(20, 80, 200);
    let bounds = Rectangle::with_size(Size::new(64.0, 32.0));

    let ext_pattern = DashPattern::new([
        3.0, 2.0, 4.0, 2.0, 2.0, 2.0, 5.0, 2.0, 3.0, 2.0, 4.0, 2.0, 2.0, 2.0, 3.0, 2.0, 4.0, 2.0,
    ]);
    let solid_paint =
        DecorationPaint::horizontal(DecorationLine::solid(6.0, ink), Point::new(6.0, 16.0), 52.0);
    let ext_paint = DecorationPaint::horizontal(
        DecorationLine::dashed(6.0, ink)
            .with_style(DecorationStyle::dashed_with_pattern(ext_pattern)),
        Point::new(6.0, 16.0),
        52.0,
    );

    let empty_clips = [
        (
            "zero_width_fractional",
            Rectangle::new(Point::new(10.3, 0.0), Size::new(0.0, 32.0)),
        ),
        (
            "negative_width_fractional",
            Rectangle::new(Point::new(10.7, 0.0), Size::new(-0.3, 32.0)),
        ),
        (
            "zero_height_fractional",
            Rectangle::new(Point::new(0.0, 16.3), Size::new(64.0, 0.0)),
        ),
        (
            "negative_height_fractional",
            Rectangle::new(Point::new(0.0, 16.7), Size::new(64.0, -0.3)),
        ),
    ];

    for (clip_name, clip) in empty_clips {
        assert!(
            solid_paint
                .clone()
                .with_visible(clip)
                .rasterize(bounds, 1.0)
                .is_none(),
            "{label} T3 rasterize {clip_name} must return None"
        );
        for (kind, paint) in [("analytic", &solid_paint), ("ext_dash", &ext_paint)] {
            let cache = DecorationCache::new();
            let clipped = paint.clone().with_visible(clip);
            let got = render_paint(&mut renderer, &clipped, &cache, size, 1.0, Vector::ZERO, bg);
            assert_exact(
                &got,
                &empty,
                &format!("{label} T3 {kind} {clip_name} must draw 0 pixels"),
            );
        }
    }
}

/// Verifies T1: `tiny-skia` strip placement suffers 0-px shift across all 3
/// truncation triggers:
/// 1. `sf = 1.5, grid = (0, 0), T = IDENTITY` with `rect.x = 4, w = 80`;
/// 2. `sf = 1.5` inside `record_in_grid` with `grid = (3, 0)` and `(-10, 0)`;
/// 3. `sf = 1.0, grid = (0, 0)` under `T = translate(-1024, 0) * scale(41)`.
#[cfg(feature = "tiny-skia")]
fn assert_tiny_skia_strip_placement_no_shift() {
    let mut renderer = luminate_testkit::gpu::tiny_skia();
    let space = Space::of(&renderer);
    let bg = Color::WHITE;
    let ink = Color::from_rgb8(20, 60, 220);

    // Trigger 1: sf = 1.5, grid = (0, 0), T = IDENTITY, rect = [4, .., 84, ..]
    // Horizontal butt stroke from x = 3.5 to x = 55.0 at sf = 1.5:
    // device start = 5.25 -> floor(5.25 - 1.0) = 4;
    // device end   = 82.5 -> ceil(82.5 + 1.0) = 84 (width = 80).
    let sf = 1.5_f32;
    let phys = Size::new(96_u32, 32_u32);
    let paint_15 = DecorationPaint::horizontal(
        DecorationLine::solid(4.0 / sf, ink).with_cap(StrokeCap::Butt),
        Point::new(3.5, 16.0 / sf),
        51.5,
    );
    let cache = DecorationCache::new();
    let got_1 = render_paint(&mut renderer, &paint_15, &cache, phys, sf, Vector::ZERO, bg);
    let want_1 = reference_rgba(&paint_15, phys, sf, Vector::ZERO, bg, space);
    assert_close(
        &got_1,
        &want_1,
        ROUNDING,
        "T1 trigger 1: sf=1.5 grid=(0,0) rect.x=4 w=80",
    );

    // Trigger 2: sf = 1.5 inside `record_in_grid` with grid = (3, 0) and (-10, 0).
    for grid in [(3_i32, 0_i32), (-10_i32, 0_i32)] {
        let tex = TextureCache::new();
        let rec_size = Size::new(96_u32, 32_u32);
        let _ = renderer.record_in_grid(&tex, rec_size, sf, grid, |nested| {
            let local_cache = DecorationCache::new();
            nested.draw_decoration(&paint_15, &local_cache);
        });
        // Composite the recorded grid texture 1:1 into a frame shifted by `-grid`
        // so recorded texel (tx, ty) lands at screen pixel (tx, ty).
        let target = FrameTarget::new(rec_size, sf).expect("target");
        renderer.begin_frame(target).expect("begin_frame");
        let drawn_bounds = Rectangle::new(
            Point::ORIGIN,
            Size::new(rec_size.width as f32 / sf, rec_size.height as f32 / sf),
        );
        renderer.draw_cached(
            &tex,
            drawn_bounds,
            drawn_bounds,
            drawn_bounds,
            Composite::new(FilterQuality::Bilinear),
        );
        let got_grid = renderer.screenshot_frame(target, bg).expect("screenshot");
        let want_grid = reference_rgba(
            &paint_15,
            rec_size,
            sf,
            Vector::new(-(grid.0 as f32) / sf, -(grid.1 as f32) / sf),
            bg,
            space,
        );
        assert_close(
            &got_grid,
            &want_grid,
            ROUNDING,
            &format!("T1 trigger 2: sf=1.5 record_in_grid grid={grid:?}"),
        );
    }

    // Trigger 3: sf = 1.0, grid = (0, 0), T = translate(-1024, 0) * scale(41).
    let t = Transformation::translate(-1024.0, 0.0) * Transformation::scale(41.0);
    let inv = t.inverse();
    let start_local = Point::new(11.0, 16.0) * inv;
    let end_local = Point::new(89.0, 16.0) * inv;
    let paint_t = DecorationPaint::new(
        DecorationLine::solid(4.0 / 41.0, ink).with_cap(StrokeCap::Butt),
        start_local,
        end_local,
    );
    let ref_paint_t = DecorationPaint::new(
        DecorationLine::solid(4.0, ink).with_cap(StrokeCap::Butt),
        Point::new(11.0, 16.0),
        Point::new(89.0, 16.0),
    );
    let target_t = FrameTarget::new(phys, 1.0).expect("target");
    renderer.begin_frame(target_t).expect("begin_frame");
    renderer.with_transformation(t, |r| {
        let local_cache = DecorationCache::new();
        r.draw_decoration(&paint_t, &local_cache);
    });
    let got_3 = renderer.screenshot_frame(target_t, bg).expect("screenshot");
    let want_3 = reference_rgba(&ref_paint_t, phys, 1.0, Vector::ZERO, bg, space);
    assert_close(
        &got_3,
        &want_3,
        ROUNDING,
        "T1 trigger 3: sf=1.0 T=translate(-1024,0)*scale(41)",
    );
}

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_style_cap_orientation_scale_matrix() {
    assert_style_cap_orientation_scale_matrix(luminate_testkit::gpu::tiny_skia, "tiny-skia");
}

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_hairline_energy_conservation() {
    assert_hairline_energy_conservation(luminate_testkit::gpu::tiny_skia, "tiny-skia");
}

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_clip_ends_behaviour() {
    assert_clip_ends_behaviour(luminate_testkit::gpu::tiny_skia, "tiny-skia");
}

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_ext_dash_over_16_segments() {
    assert_ext_dash_over_16_segments(luminate_testkit::gpu::tiny_skia, "tiny-skia");
}

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_far_coordinate_precision() {
    assert_far_coordinate_precision(luminate_testkit::gpu::tiny_skia, "tiny-skia");
}

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_steep_wavy() {
    assert_steep_wavy(luminate_testkit::gpu::tiny_skia, "tiny-skia");
}

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_degenerate_inputs_no_panic() {
    assert_degenerate_inputs_no_panic(luminate_testkit::gpu::tiny_skia, "tiny-skia");
}

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_adversarial_sdf_parity() {
    assert_adversarial_sdf_parity(luminate_testkit::gpu::tiny_skia, "tiny-skia");
}

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_infinite_visible_clip() {
    assert_infinite_visible_clip(luminate_testkit::gpu::tiny_skia, "tiny-skia");
}

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_empty_fractional_visible_clips() {
    assert_empty_fractional_visible_clips(luminate_testkit::gpu::tiny_skia, "tiny-skia");
}

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_strip_placement_no_shift() {
    assert_tiny_skia_strip_placement_no_shift();
}
