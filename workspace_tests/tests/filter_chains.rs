//! Whole chains, run by the `f32` executor (`Plan::run`, amendment A1 C4)
//! against `filter_reference`'s literal `f64` chain on images: impulses,
//! content larger than σ, transparent edges, translucent colour, high-gain
//! matrices after blurs, shadows before matrices (C5). Every measured error
//! must be within the plan's reported `error_bound()`, and that bound
//! within half a step for these chains. Extreme σ, which no reference image
//! could hold, is checked against the reference's per-texel block response.
//!
//! `FILTER_EVIDENCE=1` prints the measurements.

// Test images are a few hundred texels across: their sizes and indices
// convert between usize and i64 without wrapping.
#![allow(clippy::cast_possible_wrap)]

use filter_reference as reference;
use iced_animate::filter::chain::{DEFAULT_MAX_WORK, ERROR_BUDGET, Pass, TexelRect};
use iced_animate::filter::{DropShadow, Filter, FilterList, Image};
use iced_animate::values::Length;
use iced_core::{Color, Degrees, Vector};

fn evidence() -> bool {
    std::env::var_os("FILTER_EVIDENCE").is_some()
}

/// Content: an impulse, a block with a colour ramp, a translucent block,
/// all surrounded by transparency; drawn into a `size`² image with the
/// content at `pad`.
fn content(pad: i64) -> Vec<(i64, i64, [f64; 4])> {
    let mut texels = vec![(pad, pad, [1.0, 1.0, 1.0, 1.0])];
    for y in 0..12 {
        for x in 0..16 {
            let (r, g) = (f64::from(x) / 15.0, f64::from(y) / 11.0);
            texels.push((
                pad + 4 + i64::from(x),
                pad + 3 + i64::from(y),
                [r, g, 0.3, 1.0],
            ));
        }
    }
    for y in 0..6 {
        for x in 0..5 {
            let a = 0.5;
            texels.push((pad + 24 + x, pad + 4 + y, [0.8 * a, 0.2 * a, 0.1 * a, a]));
        }
    }
    texels
}

/// The chain in both vocabularies (lengths in texels: scale 1).
struct Chain {
    name: &'static str,
    list: Vec<Filter>,
    functions: Vec<reference::Function>,
}

fn blur(sigma: f32) -> (Filter, reference::Function) {
    (
        Filter::Blur(Length::px(sigma)),
        reference::Function::Blur(f64::from(sigma)),
    )
}

fn shadow(dx: f32, dy: f32, sigma: f32, c: [f32; 4]) -> (Filter, reference::Function) {
    (
        Filter::DropShadow(
            DropShadow::new(
                Vector::new(dx, dy),
                Color::from_rgba(c[0], c[1], c[2], c[3]),
            )
            .with_blur(Length::px(sigma)),
        ),
        reference::Function::DropShadow {
            dx: f64::from(dx),
            dy: f64::from(dy),
            std_dev: f64::from(sigma),
            color: c.map(f64::from),
        },
    )
}

fn chain(name: &'static str, steps: Vec<(Filter, reference::Function)>) -> Chain {
    let (list, functions) = steps.into_iter().unzip();
    Chain {
        name,
        list,
        functions,
    }
}

fn chains() -> Vec<Chain> {
    use reference::Function as R;
    vec![
        chain("blur 0.7", vec![blur(0.7)]),
        chain("blur 5", vec![blur(5.0)]),
        chain("blur 13", vec![blur(13.0)]),
        chain(
            "blur 5, contrast 10",
            vec![blur(5.0), (Filter::Contrast(10.0), R::Contrast(10.0))],
        ),
        chain(
            "blur 13, brightness 30",
            vec![blur(13.0), (Filter::Brightness(30.0), R::Brightness(30.0))],
        ),
        chain(
            "blur 8, saturate 8",
            vec![blur(8.0), (Filter::Saturate(8.0), R::Saturate(8.0))],
        ),
        chain(
            "shadow, contrast 4",
            vec![
                shadow(3.3, -2.1, 4.0, [0.0, 0.0, 1.0, 0.6]),
                (Filter::Contrast(4.0), R::Contrast(4.0)),
            ],
        ),
        chain(
            "blur, shadow, hue, invert",
            vec![
                blur(7.0),
                shadow(10.0, 0.0, 6.5, [1.0, 0.0, 0.0, 1.0]),
                (Filter::HueRotate(Degrees(90.0)), R::HueRotate(90.0)),
                (Filter::Invert(0.3), R::Invert(0.3)),
            ],
        ),
    ]
}

#[test]
fn chains_on_images_stay_within_their_bounds() {
    let pad = 130_i64;
    let size = usize::try_from(2 * pad + 32).unwrap();
    let texels = content(pad);
    let mut source = reference::Image::new(size, size);
    let mut input = Image::new(TexelRect::new(pad, pad, pad + 32, pad + 16));
    for &(x, y, p) in &texels {
        source.set(x as usize, y as usize, p);
        input.set(x, y, p.map(|v| v as f32));
    }
    let whole = TexelRect::new(0, 0, size as i64, size as i64);
    for case in chains() {
        let list = FilterList::new(case.list.iter().copied());
        // Synthetic 30× brightness after a 13 px blur exceeds the default
        // real-time tap cap and opts into `plan_exact` for half-step accuracy;
        // every other realistic chain meets the budget under `plan(1.0)`.
        let needs_exact = case.name == "blur 13, brightness 30";
        let plan = if needs_exact {
            list.plan_exact(1.0)
        } else {
            list.plan(1.0)
        };
        let bound = plan.error_bound();
        assert!(
            bound <= ERROR_BUDGET,
            "{}: bound {} steps",
            case.name,
            bound * 255.0
        );
        assert!(
            bound <= 1.0 / 255.0,
            "{}: bound {} steps",
            case.name,
            bound * 255.0
        );
        let ours = plan.run(&input, whole);
        let want = reference::apply(&source, &case.functions);
        let mut worst = 0.0_f64;
        for y in 0..size {
            for x in 0..size {
                let got = ours.at(x as i64, y as i64);
                let exp = want.at(x as i64, y as i64);
                for c in 0..4 {
                    worst = worst.max((f64::from(got[c]) - exp[c]).abs());
                }
            }
        }
        if evidence() {
            println!(
                "{}: worst {:.4} steps, bound {:.4} steps",
                case.name,
                worst * 255.0,
                bound * 255.0
            );
        }
        assert!(
            worst <= bound,
            "{}: {} steps > bound {}",
            case.name,
            worst * 255.0,
            bound * 255.0
        );
    }
}

/// High gains after large blurs (D1), on inputs adversarial for them: low
/// values the gain keeps in range (so no clamp hides an error), as a
/// constant, as noise and as stripes, opaque and translucent, against the
/// reference's `f64` chain. The measured error must be within the plan's
/// bound, and the plan must say whether that bound meets the budget: here
/// it does for a gain of 90 (blur 13, brightness 30) and of 900 (blur 20,
/// brightness 30, contrast 10).
#[test]
fn high_gains_after_blurs_stay_within_their_bounds() {
    use reference::Function as R;
    // (name, chain, centre of the content's values, its spread): the
    // chain's gains map centre ± spread into range.
    type Case = (&'static str, Vec<(Filter, R)>, f64, f64);
    let pad = 150_i64;
    let side = 48_i64;
    let size = usize::try_from(2 * pad + side).unwrap();
    let whole = TexelRect::new(0, 0, size as i64, size as i64);
    let cases: [Case; 2] = [
        (
            "blur 13, brightness 30",
            vec![blur(13.0), (Filter::Brightness(30.0), R::Brightness(30.0))],
            0.5 / 30.0,
            0.45 / 30.0,
        ),
        (
            "blur 20, brightness 30, contrast 10",
            vec![
                blur(20.0),
                (Filter::Brightness(30.0), R::Brightness(30.0)),
                (Filter::Contrast(10.0), R::Contrast(10.0)),
            ],
            0.5 / 30.0,
            0.045 / 30.0,
        ),
    ];
    let mut seed = 0x0dd_u64;
    let mut random = move || {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    for (name, steps, centre, spread) in cases {
        let (list, functions): (Vec<Filter>, Vec<R>) = steps.into_iter().unzip();
        let filters = FilterList::new(list);
        let default_plan = filters.plan(1.0);
        for pass in default_plan.passes() {
            if let Pass::Blur(b) = pass {
                assert!(
                    b.x().work().max(b.y().work()) <= DEFAULT_MAX_WORK,
                    "{name}: default plan exceeded DEFAULT_MAX_WORK"
                );
            }
        }
        let plan = filters.plan_exact(1.0);
        let bound = plan.error_bound();
        for (content, alpha) in [
            ("constant", 1.0),
            ("noise", 1.0),
            ("stripes", 1.0),
            ("translucent noise", 0.4),
        ] {
            let mut source = reference::Image::new(size, size);
            let mut input = Image::new(TexelRect::new(pad, pad, pad + side, pad + side));
            for y in pad..pad + side {
                for x in pad..pad + side {
                    let v = match content {
                        "constant" => centre,
                        "stripes" => centre + spread * if (x / 2) % 2 == 0 { 1.0 } else { -1.0 },
                        _ => centre + spread * (2.0 * random() - 1.0),
                    };
                    // Exactly representable inputs, as both sides see them.
                    let p = [v, v * 0.9, v * 1.1, 1.0]
                        .map(|c| f64::from(c as f32))
                        .map(|c| f64::from((c * alpha) as f32));
                    let p = [p[0], p[1], p[2], alpha];
                    source.set(x as usize, y as usize, p);
                    input.set(x, y, p.map(|c| c as f32));
                }
            }
            let ours = plan.run(&input, whole);
            let want = reference::apply(&source, &functions);
            let mut worst = 0.0_f64;
            for y in 0..size as i64 {
                for x in 0..size as i64 {
                    let (got, exp) = (ours.at(x, y), want.at(x, y));
                    for c in 0..4 {
                        worst = worst.max((f64::from(got[c]) - exp[c]).abs());
                    }
                }
            }
            if evidence() {
                println!(
                    "{name} on {content}: worst {:.5} steps, bound {:.5} steps",
                    worst * 255.0,
                    bound * 255.0
                );
            }
            assert!(
                worst <= bound,
                "{name} on {content}: {} steps > bound {}",
                worst * 255.0,
                bound * 255.0
            );
        }
        assert!(
            plan.meets_budget() && bound <= ERROR_BUDGET,
            "{name}: bound {} steps",
            bound * 255.0
        );
    }
}

/// Backdrop filters' mirror edges (Filter Effects 2 §2.1): a box of mixed
/// content blurred with `edgeMode="mirror"` against the reference's index
/// reflection — exact levels, reduced ones, and σ far past the box (the
/// periodic mean) — within the plan's bound; and a box next to black, blurred
/// mirrored, never reads the black (Chromium's measured 4-px probe).
#[test]
fn mirrored_blurs_match_the_reference() {
    let size = 40_usize;
    let b = TexelRect::new(8, 6, 32, 30);
    let mut source = reference::Image::new(size, size);
    let mut input = Image::new(TexelRect::new(0, 0, size as i64, size as i64));
    for y in 0..size {
        for x in 0..size {
            // Black outside the box's right half, a ramp and a stripe in it.
            let p = if x >= 32 {
                [0.0, 0.0, 0.0, 1.0]
            } else {
                let r = x as f64 / 40.0;
                let g = if (x / 3 + y / 5) % 2 == 0 { 0.9 } else { 0.1 };
                [r, g, 0.5, 1.0]
            };
            source.set(x, y, p);
            input.set(x as i64, y as i64, p.map(|v| v as f32));
        }
    }
    for sigma in [0.0_f32, 1.5, 4.0, 9.0, 30.0, 400.0] {
        let plan = FilterList::new([Filter::Blur(Length::px(sigma))]).plan(1.0);
        let ours = plan.run_mirrored(&input, b);
        let want = reference::blur_mirrored(&source, f64::from(sigma), (8, 6, 32, 30));
        let mut worst = 0.0_f64;
        for y in b.y0..b.y1 {
            for x in b.x0..b.x1 {
                let (g, w) = (ours.at(x, y), want.at(x, y));
                for c in 0..4 {
                    worst = worst.max((f64::from(g[c]) - w[c]).abs());
                }
                // Nothing of the black past the box: red ≥ 0.2 everywhere.
                assert!(
                    g[0] > 0.19 || sigma == 0.0,
                    "σ {sigma}: read past the box at {x}"
                );
            }
        }
        let bound = plan.error_bound().max(1e-6);
        if evidence() {
            println!(
                "mirrored σ {sigma}: worst {:.5} steps, bound {:.4}",
                worst * 255.0,
                bound * 255.0
            );
        }
        assert!(
            worst <= bound,
            "σ {sigma}: {} steps > {}",
            worst * 255.0,
            bound * 255.0
        );
    }
}

/// The one pixel where llvmpipe and the software backend differ by a step
/// in `texture_cache/tests/filters.rs`'s "shadow" scene, (36, 35): the
/// executor's own `f32` alpha there, from the bytes the software backend
/// stores (the 30×30 fill of rgba(0.2, 0.6, 0.9, 0.8) at (30, 20), rounded
/// premultiplied: 41, 122, 184, 204). It lies within a hair of the rounding
/// tie 215.5: a GPU's sums in another order (FMA) land on the other side.
#[test]
fn the_llvmpipe_shadow_pixel_is_a_near_tie() {
    let mut input = Image::new(TexelRect::new(30, 20, 60, 50));
    for y in 20..50 {
        for x in 30..60 {
            input.set(x, y, [41.0, 122.0, 184.0, 204.0].map(|b: f32| b / 255.0));
        }
    }
    let plan = FilterList::new([Filter::DropShadow(
        DropShadow::new(Vector::new(7.3, -3.6), Color::from_rgba(0.1, 0.0, 0.4, 0.7))
            .with_blur(Length::px(3.2)),
    )])
    .plan(1.0);
    let out = plan.run(&input, TexelRect::new(36, 35, 37, 36));
    let alpha = f64::from(out.at(36, 35)[3]) * 255.0;
    if evidence() {
        println!("llvmpipe pixel: the executor's alpha ×255 = {alpha:.6}");
    }
    // Measured 215.499980: 2e-5 of a step from the tie, `f32` rounding.
    assert!((alpha - 215.5).abs() < 1e-4, "{alpha}");
}

/// Extreme σ: a 4×4 block of opaque white, blurred, at texels near it and
/// far from it, against the reference's literal block response. The blur
/// spreads and attenuates the block (its value is about `16/(2πσ²)`), it
/// does not make anything uniform; the error stays within the bound.
#[test]
fn extreme_blurs_spread_and_attenuate_within_their_bound() {
    let mut input = Image::new(TexelRect::new(0, 0, 4, 4));
    for y in 0..4 {
        for x in 0..4 {
            input.set(x, y, [1.0; 4]);
        }
    }
    for sigma in [1e3_f64, 1e6, 1e12, 1e20] {
        let plan = FilterList::new([Filter::Blur(Length::px(sigma as f32))]).plan(1.0);
        let bound = plan.error_bound();
        let far = (sigma * 0.8).min(2e18) as i64;
        for x in [0_i64, 2, far] {
            let out = plan.run(&input, TexelRect::new(x, 1, x + 1, 2));
            let got = f64::from(out.at(x, 1)[3]);
            let want = reference::block_axis(sigma, 0.0, 0, 4, x)
                * reference::block_axis(sigma, 0.0, 0, 4, 1);
            if evidence() {
                println!(
                    "σ {sigma:e} x {x}: ours {got:.6e}, reference {want:.6e} ({:+.3e} relative)",
                    (got - want) / want
                );
            }
            assert!(
                (got - want).abs() <= bound,
                "σ {sigma} x {x}: {got} vs {want}"
            );
            // Attenuated, not uniform: of the block's mass spread over σ².
            assert!(want < 16.0 / (2.0 * std::f64::consts::PI * sigma * sigma) * 1.01);
        }
    }
}
