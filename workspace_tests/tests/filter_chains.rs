//! Whole chains, run by the `f32` executor (`Plan::run`) against
//! `filter_reference`'s literal `f64` chain on images: impulses, content
//! larger than σ, transparent edges, translucent colour, high-gain matrices
//! after blurs, shadows before matrices. This is where the executor's
//! accuracy policy is checked: a blur at [`Accuracy::Standard`] stays within
//! half an 8-bit step of the reference; one the plan makes
//! [`Accuracy::Fine`] (a gain past `PRECISE_GAIN` after it) within the
//! level's estimate times that gain. Extreme σ, which no reference image
//! could hold, is checked against the reference's per-texel block response.

// Test images are a few hundred texels across: their sizes and indices
// convert between usize and i64 without wrapping.
#![allow(clippy::cast_possible_wrap)]

use filter_reference as reference;
use iced_animate::filter::{DropShadow, Filter, FilterList};
use iced_animate::values::Length;
use iced_core::{Color, Degrees, Vector};
use iced_texture_cache::effect::{Accuracy, ColorMatrix, Image, Pass, Plan, TexelRect};

/// Half an 8-bit step: what a Standard plan stays within.
const HALF_STEP: f64 = 0.5 / 255.0;

/// What the policy promises for `list`'s plan: half a step, or, where a
/// blur's error is amplified by the gains after it, the blur level's
/// estimate times that gain (plus the half step the rest may take).
fn tolerance(list: &FilterList, plan: &Plan) -> f64 {
    let mut gain = 1.0_f64;
    let mut worst = HALF_STEP;
    for (i, filter) in list.filters().iter().enumerate() {
        if matches!(filter, Filter::Blur(_) | Filter::DropShadow(_)) {
            let after: f64 = list.filters()[i + 1..]
                .iter()
                .filter_map(ColorMatrix::of)
                .map(|m| m.gain())
                .product();
            gain = gain.max(after);
        }
    }
    let level = plan
        .passes()
        .iter()
        .find_map(|pass| match pass {
            Pass::Blur(b) => Some(b.accuracy()),
            Pass::Shadow(s) => Some(s.accuracy()),
            Pass::Matrix(_) => None,
        })
        .unwrap_or(Accuracy::Standard);
    if gain > iced_texture_cache::effect::PRECISE_GAIN {
        worst += gain * level.estimate();
    }
    worst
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
fn chains_on_images_stay_within_the_policy() {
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
        let plan = Plan::new(&list, 1.0);
        let allowed = tolerance(&list, &plan);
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
        assert!(
            worst <= allowed,
            "{}: {} steps > {} allowed",
            case.name,
            worst * 255.0,
            allowed * 255.0
        );
    }
}

/// High gains after large blurs, on inputs adversarial for them: low values
/// the gain keeps in range (so no clamp hides an error), as a constant, as
/// noise and as stripes, opaque and translucent, against the reference's
/// `f64` chain: within the policy's tolerance for the Fine level the plan
/// picks, which is what keeps a gain of 30 (blur 13, brightness 30) and of
/// 300 (blur 20, brightness 30, contrast 10) usable at all.
#[test]
fn high_gains_after_blurs_stay_within_the_policy() {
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
        let plan = Plan::new(&filters, 1.0);
        assert!(plan.precise(), "{name}: a gain past 2 asks for full floats");
        let allowed = tolerance(&filters, &plan);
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
            assert!(
                worst <= allowed,
                "{name} on {content}: {} steps > {} allowed",
                worst * 255.0,
                allowed * 255.0
            );
        }
    }
}

/// Backdrop filters' mirror edges (Filter Effects 2 §2.1): a box of mixed
/// content blurred with `edgeMode="mirror"` against the reference's index
/// reflection — exact levels, reduced ones, and σ far past the box (the
/// periodic mean) — within half a step; and a box next to black, blurred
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
        let plan = Plan::new(&FilterList::new([Filter::Blur(Length::px(sigma))]), 1.0);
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
        // The policy's half step (a lone blur is Standard).
        assert!(worst <= HALF_STEP, "σ {sigma}: {} steps", worst * 255.0);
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
    let plan = Plan::new(
        &FilterList::new([Filter::DropShadow(
            DropShadow::new(Vector::new(7.3, -3.6), Color::from_rgba(0.1, 0.0, 0.4, 0.7))
                .with_blur(Length::px(3.2)),
        )]),
        1.0,
    );
    let out = plan.run(&input, TexelRect::new(36, 35, 37, 36));
    let alpha = f64::from(out.at(36, 35)[3]) * 255.0;
    // Measured 215.499980: 2e-5 of a step from the tie, `f32` rounding.
    assert!((alpha - 215.5).abs() < 1e-4, "{alpha}");
}

/// Extreme σ: a 4×4 block of opaque white, blurred, at texels near it and
/// far from it, against the reference's literal block response. The blur
/// spreads and attenuates the block (its value is about `16/(2πσ²)`), it
/// does not make anything uniform. Past `MAX_SIGMA` (1e6 texels) the plan
/// blurs by `MAX_SIGMA`: both that and the reference are then far below a
/// step (about 2.5e-12 and less).
#[test]
fn extreme_blurs_spread_and_attenuate() {
    let mut input = Image::new(TexelRect::new(0, 0, 4, 4));
    for y in 0..4 {
        for x in 0..4 {
            input.set(x, y, [1.0; 4]);
        }
    }
    for sigma in [1e3_f64, 1e6, 1e12, 1e20] {
        let plan = Plan::new(
            &FilterList::new([Filter::Blur(Length::px(sigma as f32))]),
            1.0,
        );
        let far = (sigma.min(1e6) * 0.8) as i64;
        for x in [0_i64, 2, far] {
            let out = plan.run(&input, TexelRect::new(x, 1, x + 1, 2));
            let got = f64::from(out.at(x, 1)[3]);
            let want = reference::block_axis(sigma, 0.0, 0, 4, x)
                * reference::block_axis(sigma, 0.0, 0, 4, 1);
            // Relative to the block's peak response: the reduced levels'
            // estimate (Standard: 0.3 of a step at full scale) scaled by it.
            let peak = 16.0 / (2.0 * std::f64::consts::PI * sigma.min(1e6).powi(2));
            let allowed = if sigma <= 1e6 {
                peak * 0.05
            } else {
                // Clamped: both invisible.
                1e-9
            };
            assert!(
                (got - want).abs() <= allowed,
                "σ {sigma} x {x}: {got} vs {want}"
            );
            // Attenuated, not uniform: of the block's mass spread over σ².
            assert!(want < 16.0 / (2.0 * std::f64::consts::PI * sigma * sigma) * 1.01);
        }
    }
}
