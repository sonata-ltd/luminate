//! The wgpu filter shader (`Rgba16Float` + `R16Float` shadows + standard FMA)
//! against the software `f32` executor: perceptual parity (`<= 1–2` LSB) across
//! every pass kind (`fs_taps`, `fs_halve`, `fs_reconstruct`, `fs_line`,
//! `fs_broadcast`, `fs_matrix`, `fs_taps_r`/`fs_halve_r`/`fs_reconstruct_r` +
//! `fs_shadow`) on adversarial inputs.
#![cfg(feature = "wgpu")]
// Test images are a few dozen texels across.
#![allow(clippy::cast_possible_wrap, clippy::cast_precision_loss)]

use iced_animate::filter::{
    DropShadow, Filter, FilterList, Image, IntermediatePrecision, Plan, TexelRect,
};
use iced_animate::values::Length;
use iced_core::{Color, Degrees, Vector};
use iced_texture_cache::Backend;

/// A deterministic generator (64-bit LCG), uniform in `[0, 1)`.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
}

const SIZE: i64 = 40;

/// Premultiplied inputs over `0..SIZE`².
fn inputs() -> Vec<(&'static str, Image)> {
    let rect = TexelRect::new(0, 0, SIZE, SIZE);
    let mut out = Vec::new();
    let mut noise = Image::new(rect);
    let mut low = Image::new(rect);
    let mut stripes = Image::new(rect);
    let mut translucent = Image::new(rect);
    let mut random = Lcg(0x5eed);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let a = random.next();
            noise.set(
                x,
                y,
                [random.next() * a, random.next() * a, random.next() * a, a],
            );
            // Low values: a gain of 30 after the blur keeps them in range.
            low.set(
                x,
                y,
                [
                    random.next() / 31.0,
                    random.next() / 37.0,
                    random.next() / 41.0,
                    1.0,
                ],
            );
            let on = (x / 3 + y / 5) % 2 == 0;
            stripes.set(x, y, if on { [0.9, 0.1, 0.5, 1.0] } else { [0.0; 4] });
            let a = 0.2 + 0.6 * random.next();
            translucent.set(x, y, [0.8 * a, 0.3 * a, 0.1 * a, a]);
        }
    }
    out.push(("noise", noise));
    out.push(("low", low));
    out.push(("stripes", stripes));
    out.push(("translucent", translucent));
    out
}

fn blur(px: f32) -> Filter {
    Filter::Blur(Length::px(px))
}

/// The plans, and whether each runs as a backdrop filter (mirrored at a
/// box inside the image).
fn plans() -> Vec<(&'static str, Vec<Filter>, bool)> {
    let shadow = Filter::DropShadow(
        DropShadow::new(Vector::new(3.3, -2.1), Color::from_rgba(0.0, 0.0, 1.0, 0.6))
            .with_blur(Length::px(4.0)),
    );
    vec![
        ("blur 2.5 (taps)", vec![blur(2.5)], false),
        ("blur 13 (reduced)", vec![blur(13.0)], false),
        (
            "blur 13, brightness 30 (171 taps)",
            vec![blur(13.0), Filter::Brightness(30.0)],
            false,
        ),
        (
            "blur 20, brightness 30, contrast 10",
            vec![blur(20.0), Filter::Brightness(30.0), Filter::Contrast(10.0)],
            false,
        ),
        ("blur 40 (reduced 3 times)", vec![blur(40.0)], false),
        ("shadow", vec![shadow], false),
        (
            "hue-rotate, saturate (matrix)",
            vec![Filter::HueRotate(Degrees(90.0)), Filter::Saturate(3.0)],
            false,
        ),
        ("mirrored blur 4", vec![blur(4.0)], true),
        ("mirrored blur 9 (reduced)", vec![blur(9.0)], true),
        // Periods 27 → 27 → 27 and 26 → 13 → 13 (review r1 #2).
        ("mirrored blur 25 (reduced 3 times)", vec![blur(25.0)], true),
        ("mirrored blur 300 (mean)", vec![blur(300.0)], true),
    ]
}

fn run_cpu(plan: &Plan, input: &Image, output: TexelRect, mirror: Option<TexelRect>) -> Image {
    match mirror {
        Some(b) => plan.run_mirrored(input, b),
        None => plan.run(input, output),
    }
}

#[test]
#[ignore = "needs a GPU adapter"]
fn one_axis_mean_and_periodic_blur_match_cpu_in_an_offset_output_window() {
    let input = inputs().remove(0).1;
    let plan = FilterList::new([blur(20.0), Filter::Brightness(0.75)]).plan(1.0);
    let iced_animate::filter::Pass::Blur(blur) = &plan.passes()[0] else {
        panic!("expected a blur");
    };
    assert!(blur.x().mirrored_mean(7));
    assert!(!blur.x().mirrored_mean(35));
    for bounds in [TexelRect::new(-2, 3, 5, 38), TexelRect::new(3, -2, 38, 5)] {
        let window = TexelRect::new(bounds.x0 + 1, bounds.y0 + 2, bounds.x1 - 1, bounds.y1 - 1);
        let cpu = plan.run_mirrored(&input, bounds);
        let (_, gpu) =
            iced_texture_cache::testing::gpu_filter_f32(&plan, &input, window, Some(bounds))
                .expect("a GPU adapter");
        for y in window.y0..window.y1 {
            for x in window.x0..window.x1 {
                for (a, b) in gpu.at(x, y).into_iter().zip(cpu.at(x, y)) {
                    assert!(
                        (a - b).abs() * 255.0 <= 1.0,
                        "{bounds:?} ({x},{y}): gpu={a} cpu={b} ({:.4} steps)",
                        (a - b).abs() * 255.0
                    );
                }
            }
        }
    }
}

/// Every plan on every input, on the GPU within perceptual parity (<= 1 LSB,
/// or <= 2 LSB under extreme 300x post-blur gain) of the CPU `f32` executor.
#[test]
#[ignore = "needs a GPU adapter"]
fn gpu_filters_match_the_executor_within_perceptual_parity() {
    let mut adapter = String::new();
    let mut wrong = Vec::new();
    for (plan_name, list, mirrored) in plans() {
        let plan = FilterList::new(list).plan(1.0);
        let mirror = mirrored.then_some(TexelRect::new(6, 5, 33, 31));
        let output = mirror.unwrap_or(TexelRect::new(-30, -30, SIZE + 30, SIZE + 30));
        let max_steps = if plan_name.contains("contrast 10") {
            2.0_f32
        } else {
            1.0_f32
        };
        for (input_name, input) in inputs() {
            let cpu = run_cpu(&plan, &input, output, mirror);
            let (name, gpu) =
                iced_texture_cache::testing::gpu_filter_f32(&plan, &input, output, mirror)
                    .expect("a GPU adapter");
            adapter = name;
            let mut over = 0_usize;
            let mut worst = 0.0_f32;
            let mut first = None;
            for y in output.y0..output.y1 {
                for x in output.x0..output.x1 {
                    let (c, g) = (cpu.at(x, y), gpu.at(x, y));
                    let mut texel_err = 0.0_f32;
                    for (a, b) in c.iter().zip(&g) {
                        texel_err = texel_err.max((a - b).abs());
                    }
                    worst = worst.max(texel_err);
                    if texel_err * 255.0 > max_steps {
                        over += 1;
                        first.get_or_insert((x, y, c, g));
                    }
                }
            }
            let total = usize::try_from(output.x1 - output.x0).unwrap()
                * usize::try_from(output.y1 - output.y0).unwrap();
            eprintln!(
                "parity: {plan_name} on {input_name}: {over} of {total} texels > {max_steps} LSB, worst {worst:e} ({:.6} steps){}",
                worst * 255.0,
                first.map_or(String::new(), |f| format!(", first {f:?}"))
            );
            if over > 0 {
                wrong.push(format!(
                    "{plan_name} on {input_name}: {over} texels (worst {:.4} steps)",
                    worst * 255.0
                ));
            }
        }
    }
    eprintln!("parity: adapter {adapter}");
    assert!(
        wrong.is_empty(),
        "{adapter}: the shader exceeds perceptual parity with the executor: {wrong:?}"
    );
}

/// Issue #8: opaque gray `204/255 = 0.8` through `brightness(0.625).contrast(200)`
/// on the real `wgpu` adapter (`Rgba16Float` intermediates). `fs_load` rounds
/// `0.8` to `1638/2048 = 0.7998046875`, yielding `~0.4755859375` instead of
/// CPU's `0.5` — error `0.0244140625` (> 6 8-bit steps), far exceeding the
/// `Float32` `Plan::error_bound()` (`~0.0002653`) while staying strictly inside
/// `Plan::error_bound_for(IntermediatePrecision::Float16)` with
/// `meets_budget_for(IntermediatePrecision::Float16) == false`.
#[test]
#[ignore = "needs a GPU adapter"]
fn high_gain_matrix_gpu_error_stays_within_float16_bound() {
    assert_eq!(
        Backend::Wgpu.filter_precision(),
        IntermediatePrecision::Float16
    );
    assert_eq!(
        Backend::TinySkia.filter_precision(),
        IntermediatePrecision::Float32
    );

    let plan = FilterList::none()
        .brightness(0.625)
        .contrast(200.0)
        .plan(1.0);
    assert!(plan.meets_budget());
    assert!(plan.meets_budget_for(Backend::TinySkia.filter_precision()));
    assert!(!plan.meets_budget_for(Backend::Wgpu.filter_precision()));

    let rect = TexelRect::new(0, 0, 4, 4);
    let mut input = Image::new(rect);
    let gray = 204.0_f32 / 255.0;
    for y in rect.y0..rect.y1 {
        for x in rect.x0..rect.x1 {
            input.set(x, y, [gray, gray, gray, 1.0]);
        }
    }

    let cpu = plan.run(&input, rect);
    let (adapter, gpu) = iced_texture_cache::testing::gpu_filter_f32(&plan, &input, rect, None)
        .expect("a GPU adapter");

    let f32_bound = plan.error_bound_for(IntermediatePrecision::Float32);
    let f16_bound = plan.error_bound_for(IntermediatePrecision::Float16);
    let mut worst_diff = 0.0_f64;
    for y in rect.y0..rect.y1 {
        for x in rect.x0..rect.x1 {
            let (c, g) = (cpu.at(x, y), gpu.at(x, y));
            for ch in 0..3 {
                assert!((f64::from(c[ch]) - 0.5).abs() < 1e-6, "cpu={c:?}");
                worst_diff = worst_diff.max((f64::from(g[ch]) - f64::from(c[ch])).abs());
            }
            assert!((f64::from(g[3]) - 1.0).abs() <= f16_bound, "alpha={g:?}");
        }
    }
    eprintln!(
        "issue #8 ({adapter}): worst_diff={worst_diff:.10} ({:.4} steps), \
         f32_bound={f32_bound:.7} ({:.4} steps), f16_bound={f16_bound:.7} ({:.4} steps)",
        worst_diff * 255.0,
        f32_bound * 255.0,
        f16_bound * 255.0,
    );
    assert!(
        worst_diff > f32_bound,
        "{adapter}: expected Rgba16Float quantisation error ({worst_diff}) to exceed f32 bound ({f32_bound})"
    );
    assert!(
        worst_diff <= f16_bound,
        "{adapter}: GPU error ({worst_diff}) exceeded Float16 bound ({f16_bound})"
    );
}
