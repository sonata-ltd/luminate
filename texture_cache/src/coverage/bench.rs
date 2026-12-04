//! CPU timings of the core per pixel class (`#[ignore]`: run with
//! `cargo test --release -p iced_texture_cache --lib coverage::bench -- --ignored --nocapture`).

use std::time::Instant;

use super::Q;
use super::geometry::{PlaneInput, footprint};
use super::run::{ElementOp, RunElement, Space, evaluate_pixel};

const I: [f32; 16] = [
    1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
];

fn turned(deg: f32, x: f32, y: f32) -> [f32; 16] {
    let (s, c) = deg.to_radians().sin_cos();
    let mut m = I;
    m[0] = c;
    m[1] = s;
    m[4] = -s;
    m[5] = c;
    m[12] = x;
    m[13] = y;
    m
}

fn time(label: &str, pixels: &[(i32, i32)], elements: &[RunElement<'_>], samples: &[[Q; 4]]) {
    let dst: [Q; 4] = std::array::from_fn(|_| Q::from_integer(0.into()));
    let start = Instant::now();
    let mut n = 0_u32;
    for &(px, py) in pixels {
        let _ = evaluate_pixel(elements, samples, &dst, Space::Linear, px, py).expect("decided");
        n += 1;
    }
    let per = start.elapsed().as_secs_f64() / f64::from(n.max(1));
    println!("{label}: {n} pixels, {:.2} µs per pixel", per * 1e6);
    // The certified f64 tier on the same pixels; undecided ones fall back
    // to the exact evaluator (counted, and timed with it).
    let fs: Vec<[super::fast::F; 4]> = samples
        .iter()
        .map(|s| {
            s.clone()
                .map(|v| super::fast::F::from_q(&v).expect("finite"))
        })
        .collect();
    let fd = [super::fast::F::ZERO; 4];
    let start = Instant::now();
    let mut fallback = 0_u32;
    for &(px, py) in pixels {
        if super::run::evaluate_pixel_fast(elements, &fs, &fd, Space::Linear, px, py).is_none() {
            fallback += 1;
            let _ =
                evaluate_pixel(elements, samples, &dst, Space::Linear, px, py).expect("decided");
        }
    }
    let per = start.elapsed().as_secs_f64() / f64::from(n.max(1));
    println!(
        "{label}, certified f64 tier: {:.3} µs per pixel ({fallback} exact fallbacks)",
        per * 1e6
    );
}

#[test]
#[ignore = "timing"]
fn bench_pixel_classes() {
    let half: [Q; 4] = [0.5, 0.25, 0.0, 0.5].map(|v| Q::from_float(v).unwrap());
    // interior of an upright plane
    let upright = footprint(&PlaneInput::plain(I, [0.0, 0.0, 100.0, 100.0]), 1.0)
        .unwrap()
        .unwrap();
    let e = [RunElement {
        footprint: &upright,
        block: 0,
        op: ElementOp::Over,
    }];
    let interior: Vec<(i32, i32)> = (10..40)
        .flat_map(|y| (10..40).map(move |x| (x, y)))
        .collect();
    time(
        "interior, 1 plane",
        &interior,
        &e,
        std::slice::from_ref(&half),
    );
    // a turned plane's edge
    let tp = footprint(
        &PlaneInput::plain(turned(17.0, 20.3, 10.7), [0.0, 0.0, 60.0, 40.0]),
        1.0,
    )
    .unwrap()
    .unwrap();
    let e2 = [RunElement {
        footprint: &tp,
        block: 0,
        op: ElementOp::Over,
    }];
    let edge: Vec<(i32, i32)> = (0..80)
        .flat_map(|y| (0..80).map(move |x| (x, y)))
        .filter(|&(x, y)| tp.classify(x, y) == super::geometry::Class::Edge)
        .collect();
    time(
        "straight edge, 1 plane",
        &edge,
        &e2,
        std::slice::from_ref(&half),
    );
    // a rounded corner
    let mut rp = PlaneInput::plain(turned(9.0, 10.25, 10.5), [0.0, 0.0, 50.0, 50.0]);
    rp.radii = [[12.0, 12.0]; 4];
    let rf = footprint(&rp, 1.0).unwrap().unwrap();
    let e3 = [RunElement {
        footprint: &rf,
        block: 0,
        op: ElementOp::Over,
    }];
    // Pixels some corner's square reaches (not the straight sides).
    let arc: Vec<(i32, i32)> = (0..70)
        .flat_map(|y| (0..70).map(move |x| (x, y)))
        .filter(|&(x, y)| {
            rf.classify(x, y) == super::geometry::Class::Edge
                && rf.arcs.iter().any(|a| !a.misses(x, y))
        })
        .take(200)
        .collect();
    time(
        "rounded edge, 1 plane",
        &arc,
        &e3,
        std::slice::from_ref(&half),
    );
    // four stacked interior planes
    let e4: Vec<RunElement<'_>> = (0..4)
        .map(|b| RunElement {
            footprint: &upright,
            block: b,
            op: ElementOp::Over,
        })
        .collect();
    let s4 = vec![half.clone(), half.clone(), half.clone(), half];
    time("interior, 4 planes", &interior, &e4, &s4);
}
