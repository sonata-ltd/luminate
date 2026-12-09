//! The wgpu filter shader (half- or full-float intermediates, as the plan
//! asks) against the software `f32` executor: within 2 levels across
//! every pass kind (`fs_taps`, `fs_halve`, `fs_reconstruct`, `fs_line`,
//! `fs_broadcast`, `fs_matrix`, `fs_taps_r`/`fs_halve_r`/`fs_reconstruct_r` +
//! `fs_shadow`) on adversarial inputs.
#![cfg(feature = "wgpu")]
// Test images are a few dozen texels across.
#![allow(clippy::cast_possible_wrap, clippy::cast_precision_loss)]

use iced_animate::filter::{DropShadow, Filter, FilterList};
use iced_animate::values::Length;
use iced_core::{Color, Degrees, Vector};
use iced_texture_cache::effect::{Image, Pass, Plan, TexelRect};

// A deterministic generator: the testkit's 64-bit LCG, uniform in `[0, 1)`.
use luminate_testkit::rng::Lcg;
use luminate_testkit::tolerance::{CROSS_BACKEND, GPU_VS_REFERENCE, ROUNDING, Tolerance};

/// A chain on half floats (an adapter that cannot render 32-bit floats):
/// 0.8's rounding (1.95e-4) times the gain of 125 is 6.2 levels, within
/// [`CROSS_BACKEND`]'s 8.
const HALF_FLOAT: Tolerance = CROSS_BACKEND.because(
    "a half-float GPU chain against the f32 reference: 0.8's rounding times a gain of 125, <= 8 levels",
);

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
            let a = random.unit_f32();
            noise.set(
                x,
                y,
                [
                    random.unit_f32() * a,
                    random.unit_f32() * a,
                    random.unit_f32() * a,
                    a,
                ],
            );
            // Low values: a gain of 30 after the blur keeps them in range.
            low.set(
                x,
                y,
                [
                    random.unit_f32() / 31.0,
                    random.unit_f32() / 37.0,
                    random.unit_f32() / 41.0,
                    1.0,
                ],
            );
            let on = (x / 3 + y / 5) % 2 == 0;
            stripes.set(x, y, if on { [0.9, 0.1, 0.5, 1.0] } else { [0.0; 4] });
            let a = 0.2 + 0.6 * random.unit_f32();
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
    let plan = Plan::new(
        &FilterList::new([blur(20.0), Filter::Brightness(0.75)]),
        1.0,
    );
    let Pass::Blur(blur) = &plan.passes()[0] else {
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
                        (a - b).abs() * 255.0 <= f32::from(ROUNDING.levels),
                        "{bounds:?} ({x},{y}): gpu={a} cpu={b} ({:.4} steps; {})",
                        (a - b).abs() * 255.0,
                        ROUNDING.reason
                    );
                }
            }
        }
    }
}

/// Every plan on every input, on the GPU within 2 levels of the CPU `f32`
/// executor (tolerance policy: GPU output against the reference).
#[test]
#[ignore = "needs a GPU adapter"]
fn gpu_filters_match_the_executor_within_perceptual_parity() {
    let mut adapter = String::new();
    let mut wrong = Vec::new();
    for (plan_name, list, mirrored) in plans() {
        let plan = Plan::new(&FilterList::new(list), 1.0);
        let mirror = mirrored.then_some(TexelRect::new(6, 5, 33, 31));
        let output = mirror.unwrap_or(TexelRect::new(-30, -30, SIZE + 30, SIZE + 30));
        let max_steps = f32::from(GPU_VS_REFERENCE.levels);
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
            if over > 0 {
                wrong.push(format!(
                    "{plan_name} on {input_name}: {over} of {total} texels (worst {:.4} steps, first {first:?})",
                    worst * 255.0
                ));
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "{adapter}: the shader exceeds perceptual parity with the executor ({}): {wrong:?}",
        GPU_VS_REFERENCE.reason
    );
}

/// Whether the adapter `gpu_filter_f32` picks (same backends and power
/// preference) may render into `Rgba32Float`, which the filter pipelines
/// probe for their precise plans.
fn renders_full_floats() -> bool {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::from_env().unwrap_or(wgpu::Backends::PRIMARY),
        ..Default::default()
    });
    let adapter = iced_test::futures::futures::executor::block_on(instance.request_adapter(
        &wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
        },
    ))
    .expect("a GPU adapter");
    adapter
        .get_texture_format_features(wgpu::TextureFormat::Rgba32Float)
        .allowed_usages
        .contains(wgpu::TextureUsages::RENDER_ATTACHMENT)
}

/// Opaque gray `204/255 = 0.8` through `brightness(0.625) contrast(200)`
/// (a gain of 125) on the real adapter. A half-float input would round `0.8`
/// to `0.7998046875` and the gain turn that into about 6 steps; the plan
/// asks for full-float intermediates instead, so the GPU gives the CPU's
/// `0.5`: within 2 levels (GPU against the reference, tolerance policy).
#[test]
#[ignore = "needs a GPU adapter"]
fn high_gain_matrix_chains_run_on_full_floats() {
    let plan = Plan::new(&FilterList::none().brightness(0.625).contrast(200.0), 1.0);
    assert!(plan.precise(), "a gain of 125 asks for full floats");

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
    // Full floats: GPU_VS_REFERENCE. An adapter that cannot render 32-bit
    // floats (GL/GLES: wgpu's downlevel format rules) runs the chain on
    // half floats: HALF_FLOAT.
    let tolerance = if renders_full_floats() {
        GPU_VS_REFERENCE
    } else {
        HALF_FLOAT
    };
    for y in rect.y0..rect.y1 {
        for x in rect.x0..rect.x1 {
            let (c, g) = (cpu.at(x, y), gpu.at(x, y));
            for ch in 0..4 {
                assert!(
                    (f64::from(g[ch]) - f64::from(c[ch])).abs() * 255.0
                        <= f64::from(tolerance.levels),
                    "{adapter}: gpu {g:?} cpu {c:?} (at most {} levels: {})",
                    tolerance.levels,
                    tolerance.reason
                );
            }
        }
    }
}
