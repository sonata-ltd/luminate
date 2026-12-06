//! Corner-mask coverage validated against the independent `filter_reference`
//! double-double disc quadrature across radii 1 to 1e9.

use filter_reference::disc::disc_cell_area;
use iced_texture_cache::effect::CornerMask;
use iced_texture_cache::testing::{corner_mask_exact_area, corner_mask_in_corner_square};

/// The most a corner texel's area as [`CornerMask`] evaluates it in `f64`
/// may differ from the exact area: five times the analysis of `disc_part`
/// (about ten roundings of the texel's unit area, 2e-15), which also
/// covers the reference's quadrature (`filter_reference::disc`, within
/// 1e-14 of the analytic cases).
const AREA_ERROR: f64 = 1e-14;

/// Review r1 #11: a corner's coverage against the independent reference
/// (`filter_reference::disc`: quadrature in double-double, no closed
/// form), for radii from 1 to 1e9 and texels on and beside the arc at
/// angles from the tangents to the diagonal (the review's texel
/// (29289321, 29289321) at radius 1e8 among them).
#[test]
fn large_corners_keep_their_coverage() {
    let mut worst = (0.0_f64, 0.0_f64, 0_i64, 0_i64);
    let mut worst64 = 0.0_f64;
    let mut failures = Vec::new();
    for radius in [
        1.0_f32, 2.5, 7.3, 64.0, 1000.25, 1e5, 1e6, 1e7, 1e8, 3e8, 1e9,
    ] {
        let side = 2.0 * radius + 4.0;
        let mask = CornerMask::new([0.0, 0.0, side, side], [radius, 0.0, 0.0, 0.0]);
        let r = mask.radii()[0];
        let [x0, y0, x1, y1] = mask.rect();
        let mut texels = vec![(29_289_321, 29_289_321)];
        for degrees in [
            0.0_f64, 0.01, 1.0, 5.0, 15.0, 30.0, 45.0, 60.0, 75.0, 85.0, 89.0, 89.99, 90.0,
        ] {
            let angle = degrees.to_radians();
            let (px, py) = (r - r * angle.cos(), r - r * angle.sin());
            for dy in -1..=1 {
                for dx in -1..=1 {
                    texels.push((px.floor() as i64 + dx, py.floor() as i64 + dy));
                }
            }
        }
        for (x, y) in texels {
            let (tx0, ty0) = (x as f64, y as f64);
            let (tx1, ty1) = (tx0 + 1.0, ty0 + 1.0);
            let overlap = |a0: f64, a1: f64, b0: f64, b1: f64| (a1.min(b1) - a0.max(b0)).max(0.0);
            let inside = overlap(tx0, tx1, x0, x1) * overlap(ty0, ty1, y0, y1);
            let (sx0, sx1) = (tx0.max(x0), tx1.min(x0 + r));
            let (sy0, sy1) = (ty0.max(y0), ty1.min(y0 + r));
            let cut = if sx1 > sx0 && sy1 > sy0 {
                (sx1 - sx0) * (sy1 - sy0) - disc_cell_area(r, x0 + r, y0 + r, sx0, sx1, sy0, sy1)
            } else {
                0.0
            };
            let want = (inside - cut).clamp(0.0, 1.0);
            if corner_mask_in_corner_square(&mask, x, y) {
                let exact = corner_mask_exact_area(&mask, x, y);
                let error = (exact - want).abs();
                worst64 = worst64.max(error);
                if error > AREA_ERROR {
                    failures.push(format!(
                        "radius {radius}, texel ({x}, {y}): f64 area {exact} vs {want}",
                    ));
                }
            }
            let got = f64::from(mask.coverage(x, y));
            let half_step = f64::from(f32::EPSILON) * want.max(f64::from(f32::MIN_POSITIVE)) / 2.0;
            let error = (got - want).abs();
            if error > worst.0 {
                worst = (error, f64::from(radius), x, y);
            }
            if error > half_step + AREA_ERROR {
                failures.push(format!(
                    "radius {radius}, texel ({x}, {y}): {got} vs {want}"
                ));
            }
        }
    }
    eprintln!(
        "corner coverage: worst {:e} at radius {}, texel ({}, {}); f64 area worst {worst64:e}",
        worst.0, worst.1, worst.2, worst.3
    );
    assert!(failures.is_empty(), "{failures:#?}");
}
