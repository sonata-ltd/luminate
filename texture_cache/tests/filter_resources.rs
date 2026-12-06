//! The wgpu filter pipelines' resources (item 4, outside review round 1):
//! the intermediate pool stays within its budget and ages out (#1), no
//! intermediate is ever past the device's largest texture side, real or
//! simulated, and the result is still the executor's bit for bit (#2), and
//! a region the filter cannot reach is transparent, never a pooled
//! texture's leftovers (#4).
#![cfg(feature = "wgpu")]
// Test images are a few hundred texels across.
#![allow(clippy::cast_possible_wrap, clippy::cast_precision_loss)]

use iced_animate::filter::{DropShadow, Filter, FilterList, Image, Plan, TexelRect};
use iced_animate::values::Length;
use iced_core::{Color, Size, Vector};
use iced_texture_cache::testing::{self, GpuFilters};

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

/// Translucent noise over `rect`, premultiplied.
fn noise(rect: TexelRect, seed: u64) -> Image {
    let mut random = Lcg(seed);
    let mut image = Image::new(rect);
    for y in rect.y0..rect.y1 {
        for x in rect.x0..rect.x1 {
            let a = random.next();
            image.set(
                x,
                y,
                [random.next() * a, random.next() * a, random.next() * a, a],
            );
        }
    }
    image
}

fn blur(px: f32) -> Filter {
    Filter::Blur(Length::px(px))
}

fn plan(filters: Vec<Filter>) -> Plan {
    FilterList::new(filters).plan(1.0)
}

/// Texels of `a` and `b` over `rect` differing by more than 1 LSB (`1/255`).
fn differing(a: &Image, b: &Image, rect: TexelRect) -> usize {
    let mut count = 0;
    for y in rect.y0..rect.y1 {
        for x in rect.x0..rect.x1 {
            let (first, second) = (a.at(x, y), b.at(x, y));
            if first
                .iter()
                .zip(&second)
                .any(|(f, s)| (f - s).abs() * 255.0 > 1.0)
            {
                count += 1;
            }
        }
    }
    count
}

/// #1: a filtered picture resized every frame while its blur animates
/// asks for new intermediate sizes every frame; the pool keeps no more than
/// its budget after any run, and nothing once the filter has been idle for
/// the pool's idle frames.
#[test]
#[ignore = "needs a GPU adapter"]
fn the_intermediate_pool_stays_within_its_budget_and_ages_out() {
    let filters = GpuFilters::new().expect("a GPU adapter");
    let mut most = 0_u64;
    for frame in 0..96_i64 {
        let side = 200 + 3 * frame;
        let input = noise(TexelRect::new(0, 0, side, side), 7);
        let p = plan(vec![blur(2.0 + 0.4 * frame as f32)]);
        let output = TexelRect::new(-8, -8, side + 8, side + 8);
        let _ = filters.run_f32(&p, &input, output, None);
        filters.frame_boundary();
        let bytes = filters.pool_bytes();
        most = most.max(bytes);
        assert!(
            bytes <= testing::FILTER_POOL_BUDGET,
            "frame {frame}: the pool holds {bytes} bytes, past its budget of {}",
            testing::FILTER_POOL_BUDGET
        );
    }
    eprintln!(
        "{}: the pool held at most {most} bytes (budget {})",
        filters.adapter(),
        testing::FILTER_POOL_BUDGET
    );
    for _ in 0..=testing::FILTER_POOL_IDLE_FRAMES {
        filters.frame_boundary();
    }
    assert_eq!(filters.pool_bytes(), 0, "an idle pool releases everything");
}

/// #2, the review's case on a real limit: a backdrop box as wide as the
/// device allows (wgpu's default limits: 8 192), mirrored, `blur(1px)`.
/// Its mirrored extension used to be 8 200 texels wide.
#[test]
#[ignore = "needs a GPU adapter"]
fn a_mirrored_blur_of_a_box_at_the_device_limit_stays_within_it() {
    let filters = GpuFilters::new().expect("a GPU adapter");
    let side = i64::from(filters.max_texture_side());
    let rect = TexelRect::new(0, 0, side, 1);
    let input = noise(rect, 11);
    let p = plan(vec![blur(1.0)]);
    let gpu = filters.run_f32(&p, &input, rect, Some(rect));
    let cpu = p.run_mirrored(&input, rect);
    assert!(filters.largest_intermediate() <= filters.max_texture_side());
    assert_eq!(differing(&gpu, &cpu, rect), 0, "{}", filters.adapter());
}

/// #2 under a simulated limit: mirrored blurs whose extensions reach far
/// past the box (reduced several times, and taps), an unmirrored chain whose
/// intermediates are past the limit (the fallback through the executor), on
/// both paths of the pipelines: every intermediate within the limit, the
/// result bit for bit the executor's (and the store's bytes the unlimited
/// GPU's).
#[test]
#[ignore = "needs a GPU adapter"]
fn intermediates_never_pass_a_simulated_limit() {
    const LIMIT: u32 = 256;
    let mut wrong = Vec::new();
    // Mirrored: boxes up to the limit, the extension up to several times it.
    for (name, filters_list, b) in [
        (
            "blur 40, box 256×3",
            vec![blur(40.0)],
            TexelRect::new(0, 0, 256, 3),
        ),
        (
            "blur 25, box 3×251",
            vec![blur(25.0)],
            TexelRect::new(5, 2, 8, 253),
        ),
        (
            "blur 1.5, box 256×2",
            vec![blur(1.5)],
            TexelRect::new(0, 0, 256, 2),
        ),
        (
            "blur 60, brightness 2, box 200×9",
            vec![blur(60.0), Filter::Brightness(2.0)],
            TexelRect::new(31, 7, 231, 16),
        ),
    ] {
        let filters = GpuFilters::new().expect("a GPU adapter");
        let input = noise(TexelRect::new(0, 0, 260, 260), 3);
        let p = plan(filters_list);
        testing::simulate_max_texture_size(Some(LIMIT));
        let gpu = filters.run_f32(&p, &input, b, Some(b));
        testing::simulate_max_texture_size(None);
        let cpu = p.run_mirrored(&input, b);
        let largest = filters.largest_intermediate();
        let n = differing(&gpu, &cpu, b);
        eprintln!("{name}: largest intermediate {largest}, {n} texels differ");
        if largest > LIMIT || n > 0 {
            wrong.push(format!("{name}: largest {largest}, {n} differ"));
        }
    }
    // Unmirrored, past the limit: the executor's result.
    let shadow = Filter::DropShadow(
        DropShadow::new(
            Vector::new(30.0, -12.5),
            Color::from_rgba(0.1, 0.2, 0.9, 0.7),
        )
        .with_blur(Length::px(6.0)),
    );
    let p = plan(vec![blur(5.0), shadow]);
    let input = noise(TexelRect::new(0, 0, 300, 280), 5);
    let output = TexelRect::new(-40, -60, 360, 320);
    let filters = GpuFilters::new().expect("a GPU adapter");
    testing::simulate_max_texture_size(Some(LIMIT));
    let gpu = filters.run_f32(&p, &input, output, None);
    testing::simulate_max_texture_size(None);
    let cpu = p.run(&input, output);
    let largest = filters.largest_intermediate();
    let n = differing(&gpu, &cpu, output);
    eprintln!("unmirrored f32: largest intermediate {largest}, {n} texels differ");
    if largest > LIMIT || n > 0 {
        wrong.push(format!("unmirrored f32: largest {largest}, {n} differ"));
    }
    // The store's path: the same bytes as without the limit.
    let (w, h) = (300_u32, 280_u32);
    let mut random = Lcg(9);
    let source: Vec<u8> = (0..w * h * 4)
        .map(|_| (random.next() * 255.0) as u8)
        .collect();
    let size = Size::new(400, 380);
    let unlimited = GpuFilters::new().expect("a GPU adapter");
    let want = unlimited.run_bytes(&p, &source, Size::new(w, h), (-40, -60), size, None);
    let filters = GpuFilters::new().expect("a GPU adapter");
    testing::simulate_max_texture_size(Some(LIMIT));
    let got = filters.run_bytes(&p, &source, Size::new(w, h), (-40, -60), size, None);
    testing::simulate_max_texture_size(None);
    let largest = filters.largest_intermediate();
    let n = want
        .iter()
        .zip(&got)
        .filter(|&(a, b)| (i32::from(*a) - i32::from(*b)).abs() > 2)
        .count();
    eprintln!("unmirrored store: largest intermediate {largest}, {n} bytes > 2 LSB");
    if largest > LIMIT || n > 0 || want.len() != got.len() {
        wrong.push(format!("unmirrored store: largest {largest}, {n} differ"));
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// #4, the review's case: after filtering one white texel, a target the
/// filter cannot reach (at (100, 100)) is transparent, for a blur, a shadow
/// and a colour matrix — not the pooled intermediates' last contents.
#[test]
#[ignore = "needs a GPU adapter"]
fn unreachable_regions_are_transparent() {
    let shadow = Filter::DropShadow(
        DropShadow::new(Vector::new(2.0, 1.0), Color::from_rgba(1.0, 1.0, 1.0, 1.0))
            .with_blur(Length::px(1.0)),
    );
    let mut wrong = Vec::new();
    for (name, list) in [
        ("blur 1", vec![blur(1.0)]),
        ("blur", vec![blur(2.0)]),
        ("shadow", vec![shadow]),
        ("invert", vec![Filter::Invert(1.0)]),
        ("blur, invert", vec![blur(1.0), Filter::Invert(0.5)]),
    ] {
        let filters = GpuFilters::new().expect("a GPU adapter");
        let p = plan(list);
        let white = [255_u8; 4];
        let near = filters.run_bytes(
            &p,
            &white,
            Size::new(1, 1),
            (-8, -8),
            Size::new(17, 17),
            None,
        );
        assert!(
            near.iter().any(|b| *b != 0),
            "{name}: the white texel draws"
        );
        // The texel alone: every intermediate one texel, as the empty
        // region's are (the review's case: blur(1px), 94 left behind).
        let one = filters.run_bytes(&p, &white, Size::new(1, 1), (0, 0), Size::new(1, 1), None);
        assert!(one.iter().any(|b| *b != 0), "{name}: the white texel draws");
        let far = filters.run_bytes(
            &p,
            &white,
            Size::new(1, 1),
            (100, 100),
            Size::new(4, 4),
            None,
        );
        if far.iter().any(|b| *b != 0) {
            wrong.push(format!("{name}: {:?}", &far[..4]));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// One chain per pass type (a colour matrix, a small and a large blur, a
/// sharp and a blurred shadow) and a chain of all,
/// with the source's rectangle, the plan's whole extent, and sub-regions
/// of it: inside, across the source's edge, the far corner, a lone texel,
/// at odd and even offsets (across reduction blocks, at both parities).
fn sub_region_cases() -> (TexelRect, Vec<(&'static str, Plan)>, Vec<TexelRect>) {
    let source = TexelRect::new(0, 0, 160, 120);
    let shadow = |blur: f32| {
        Filter::DropShadow(
            DropShadow::new(Vector::new(6.0, -4.0), Color::from_rgba(0.1, 0.0, 0.3, 0.7))
                .with_blur(Length::px(blur)),
        )
    };
    let plans = vec![
        (
            "matrix",
            plan(vec![
                Filter::Saturate(2.5),
                Filter::Invert(0.7),
                Filter::Opacity(0.6),
            ]),
        ),
        ("blur 2", plan(vec![blur(2.0)])),
        ("blur 30", plan(vec![blur(30.0)])),
        ("shadow, sharp", plan(vec![shadow(0.0)])),
        ("shadow, blurred", plan(vec![shadow(9.0)])),
        (
            "all",
            plan(vec![
                shadow(3.0),
                Filter::Sepia(0.6),
                blur(17.0),
                Filter::Opacity(0.8),
            ]),
        ),
    ];
    // Origins of both parities on each axis (and other phases of a 4-texel
    // block): a reduction anchored at the output's first texel rather than
    // the lattice shifts with that phase, so a whole run starting at the
    // same phase as every sub-region would not tell it apart.
    let subs = vec![
        TexelRect::new(13, 7, 77, 61),
        TexelRect::new(-5, -9, 40, 30),
        TexelRect::new(97, 51, 171, 133),
        TexelRect::new(41, 33, 42, 34),
        TexelRect::new(1, 3, 158, 117),
        TexelRect::new(12, 8, 76, 60),
        TexelRect::new(-6, -10, 40, 30),
        TexelRect::new(42, 34, 43, 35),
        TexelRect::new(-2, 13, 66, 90),
    ];
    (source, plans, subs)
}

/// The plan's whole output over `source`.
fn whole_extent(p: &Plan, source: TexelRect) -> TexelRect {
    p.extent(&[source])
        .into_iter()
        .reduce(|a, b| {
            TexelRect::new(
                a.x0.min(b.x0),
                a.y0.min(b.y0),
                a.x1.max(b.x1),
                a.y1.max(b.y1),
            )
        })
        .expect("an extent")
}

/// D95's prerequisite: a filter run over a sub-region of its output is
/// exactly the crop of a run over the whole (no tolerance, bit for bit in
/// `f32`), on `run`: the CPU executor or the wgpu shader.
fn assert_a_sub_region_run_is_the_crop_of_a_whole_run(
    run: &dyn Fn(&Plan, &Image, TexelRect) -> Image,
) {
    let (source, plans, subs) = sub_region_cases();
    let input = noise(source, 11);
    let mut wrong = Vec::new();
    for (name, p) in &plans {
        let whole_rect = whole_extent(p, source);
        println!("{name}: the whole run over {whole_rect:?}");
        let whole = run(p, &input, whole_rect);
        for sub in &subs {
            let part = run(p, &input, *sub);
            let count = differing(&part, &whole, *sub);
            println!("{name}, {sub:?}: {count} texels differ from the whole run's crop");
            if count != 0 {
                wrong.push(format!("{name}, {sub:?}: {count} texels"));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
fn a_sub_region_run_is_the_crop_of_a_whole_run_on_the_cpu() {
    assert_a_sub_region_run_is_the_crop_of_a_whole_run(&|p, input, output| p.run(input, output));
}

#[test]
#[ignore = "needs a GPU adapter"]
fn gpu_a_sub_region_run_is_the_crop_of_a_whole_run() {
    let filters = GpuFilters::new().expect("a GPU adapter");
    eprintln!("{}", filters.adapter());
    assert_a_sub_region_run_is_the_crop_of_a_whole_run(&|p, input, output| {
        filters.run_f32(p, input, output, None)
    });
}
