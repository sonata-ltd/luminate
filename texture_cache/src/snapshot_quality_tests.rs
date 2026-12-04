//! Independent approximation-quality evidence for D44 K2.
//!
//! Fixed-suite ceilings were reviewed after G19's report-first calibration.
//! They are quality regression budgets, not universal approximation bounds.
//! Strict backend and storage-partition equivalence remains byte-exact.

#[cfg(feature = "wgpu")]
use crate::snapshot_mip::sample_polygon;
use crate::snapshot_mip::{
    FootprintLevels, LevelChoice, StorageEncoding, choose_levels, choose_metrics, halve,
};
use filter_reference::geometry::{Point as RefPoint, Rect, polygon_average};
use iced_core::Size;

#[cfg(feature = "wgpu")]
#[path = "snapshot_quality_perimeter_tests.rs"]
mod perimeter_probe;

/// A byte certificate must enclose the canonical f32 operations, not only
/// the exact area mean. This deterministic half-tie discriminates them.
#[test]
#[expect(
    clippy::excessive_precision,
    reason = "the full decimal spells the exact f32 half-tie counterexample without rebasing the witness"
)]
fn rounded_weight_accumulation_can_differ_from_the_ideal_area_byte() {
    let bytes = [0_u8, 11, 179];
    let numerators = [1_u32, 2, 7];
    let ideal = bytes
        .iter()
        .zip(numerators)
        .map(|(&b, n)| f64::from(b) * f64::from(n) / 10.0)
        .sum::<f64>();
    let mut canonical = 0.0_f32;
    for (&byte, numerator) in bytes.iter().zip(numerators) {
        let weight = numerator as f32 / 10.0_f32;
        let product = weight * f32::from(byte);
        canonical += product;
    }
    assert_eq!(ideal, 127.5);
    assert_eq!(canonical, 127.499_992_370_605_47_f32);
    assert_eq!((ideal + 0.5).floor() as u8, 128);
    assert_eq!((f64::from(canonical) + 0.5).floor() as u8, 127);
}

struct Case {
    domain: &'static str,
    name: String,
    polygon: Vec<[f32; 2]>,
    choice: LevelChoice,
    visible: f32,
    /// Independent mid-edge SVD/log2 policy, evaluated with f64 areas below.
    /// Affine cases match the old model's Jacobian; projective secants do not.
    model: Option<(u32, f64)>,
}

#[expect(
    clippy::manual_midpoint,
    reason = "the independent calibrated SVD formula retains its authored floating-point operation order"
)]
fn case(domain: &'static str, name: String, polygon: [[f32; 2]; 4]) -> Option<Case> {
    let choice = match choose_levels(polygon) {
        FootprintLevels::Minified(choice) => choice,
        // As in the original model, quality is measured only where R2-F
        // applies. The far end of the steep floor includes D43 pixels.
        FootprintLevels::LevelZero => {
            eprintln!("K2 excluded nonminified domain={domain} case={name}");
            return None;
        }
        FootprintLevels::Invalid => panic!("invalid quality footprint: {name}"),
    };
    let p = polygon.map(|p| p.map(f64::from));
    let e = |a: usize, b: usize, c: usize, d: usize| {
        std::array::from_fn::<_, 2, _>(|i| (p[a][i] + p[b][i] - p[c][i] - p[d][i]) / 2.0)
    };
    let a = e(1, 2, 0, 3);
    let b = e(3, 2, 0, 1);
    let sum = a[0] * a[0] + a[1] * a[1] + b[0] * b[0] + b[1] * b[1];
    let det = a[0] * b[1] - a[1] * b[0];
    let major2 = (sum + (sum * sum - 4.0 * det * det).max(0.0).sqrt()) / 2.0;
    let minor2 = det * det / major2;
    let lambda = ((major2.sqrt() / 16.0).max(minor2.sqrt()).max(1.0).log2() - 2.0).max(0.0);
    Some(Case {
        domain,
        name,
        polygon: polygon.into(),
        choice,
        visible: 1.0,
        model: Some((lambda.floor() as u32, lambda.fract())),
    })
}

fn affine(major: f64, aniso: f64, degrees: f64, x: f64, y: f64) -> [[f32; 2]; 4] {
    let (s, c) = degrees.to_radians().sin_cos();
    [[x, y], [x + 1.0, y], [x + 1.0, y + 1.0], [x, y + 1.0]].map(|[x, y]| {
        [
            (512.37 + c * major * x - s * major / aniso * y) as f32,
            (512.61 + s * major * x + c * major / aniso * y) as f32,
        ]
    })
}

fn cases() -> Vec<Case> {
    let mut result = Vec::new();
    let mut candidates = 0_usize;
    // foot3.py's geometry domain, including its minor-width exclusion and
    // six-by-six pixels. Noise RNG differs; do not call this a reproduction
    // of the original model's single realization or reuse its error bound.
    for major in [3.0, 6.0, 12.0, 24.0, 48.0] {
        for aniso in [1.0, 4.0, 16.0, 64.0] {
            if major / aniso < 0.125 {
                continue;
            }
            for y in 0..6 {
                for x in 0..6 {
                    candidates += 1;
                    result.extend(case(
                        "model_geometry",
                        format!("s{major}/a{aniso}/x{x}/y{y}"),
                        affine(major, aniso, 30.0, f64::from(x) - 3.0, f64::from(y) - 3.0),
                    ));
                }
            }
        }
    }
    for major in [1.5, 3.0, 6.0, 12.0, 24.0, 48.0, 200.0] {
        for aniso in [1.0, 4.0, 16.0, 64.0] {
            for angle in [0.0, 17.0, 30.0, 45.0] {
                for phase in [0.0, 0.25, 0.5, 0.75] {
                    candidates += 1;
                    result.extend(case(
                        "extended_affine",
                        format!("s{major}/a{aniso}/r{angle}/p{phase}"),
                        affine(major, aniso, angle, phase - 0.5, phase - 0.5),
                    ));
                }
            }
        }
    }
    // The two foot2.py floors: 32-square maps to a trapezoid whose top is
    // 256 wide and bottom is64 or24 wide. These coefficients follow from
    // its four corner correspondences without a production map evaluator.
    for bottom in [64.0, 24.0] {
        let g = (256.0 / bottom - 1.0) / 32.0;
        let offset = (256.0 - bottom) / 2.0;
        for y in 0..32 {
            for x in 0..32 {
                candidates += 1;
                let points = [[x, y], [x + 1, y], [x + 1, y + 1], [x, y + 1]].map(|[x, y]| {
                    let (x, y) = (f64::from(x), f64::from(y));
                    let w = 1.0 + g * y;
                    [
                        (384.0 + (8.0 * x + offset * (1.0 + 32.0 * g) * y / 32.0) / w) as f32,
                        (384.0 + 8.0 * (1.0 + 32.0 * g) * y / w) as f32,
                    ]
                });
                result.extend(case(
                    "projective",
                    format!("bottom{bottom}/x{x}/y{y}"),
                    points,
                ));
            }
        }
    }
    eprintln!(
        "K2 eligibility candidates={candidates} minified={} excluded_nonminified={}",
        result.len(),
        candidates - result.len()
    );
    assert_eq!(candidates, 3144, "calibrated candidate coverage");
    assert_eq!(
        result.len(),
        3036,
        "calibrated R2-F eligibility (108 D43 exclusions)"
    );
    let clipped = crate::read::ReadMap::from_uniform([
        [4.0, 0.0, 8.0, 0.0],
        [0.0, 4.0, 8.0, 0.0],
        [1.0, 1.0, 0.5, 0.0],
        [0.0, 0.0, 0.0, 1.75],
    ])
    .area_footprint((0, 0))
    .expect("finite clipped footprint");
    assert!(clipped.points.len() > 4 && clipped.visible_fraction < 1.0);
    let FootprintLevels::Minified(clipped_choice) = choose_metrics(clipped.sum, clipped.det2)
    else {
        panic!("clipped quality fixture must genuinely minify");
    };
    result.push(Case {
        domain: "finite_clipped",
        name: "pentagon".into(),
        polygon: clipped.points,
        choice: clipped_choice,
        visible: clipped.visible_fraction,
        // The old four-corner SVD model has no five-vertex policy. Only
        // the independent level-zero reference is meaningful here.
        model: None,
    });
    result
}

#[derive(Default)]
struct Errors {
    max: f64,
    sum2: f64,
    count: u64,
    worst: String,
}
impl Errors {
    fn add(&mut self, error: f64, name: &str) {
        if error > self.max {
            self.max = error;
            self.worst = name.into();
        }
        self.sum2 += error * error;
        self.count += 1;
    }
    fn report(&self, pattern: &str, domain: &str, policy: &str) {
        eprintln!(
            "K2 pattern={pattern} domain={domain} policy={policy} max={:.6} rms={:.6} samples={} worst={}",
            self.max,
            (self.sum2 / self.count as f64).sqrt(),
            self.count,
            self.worst
        );
    }
}

/// Report actual squared-proxy/mantissa selection separately from an
/// independent mid-edge SVD/log2 comparator on the same bytes. The147 frozen
/// per-scenario ceilings round observed max/RMS up to0.01 byte. They never
/// apply to backend, storage-partition or sampling-path equivalence.
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "one sequential quality matrix checks every frozen scenario budget and the final coverage total together"
)]
fn k2_quality_against_independent_level_zero_box_reference() {
    const SIDE: u32 = 1024;
    let logical = Size::new(SIDE, SIDE);
    let cases = cases();
    assert_eq!(cases.len(), 3037, "includes the independent clipped case");
    let budgets: std::collections::BTreeMap<_, _> = include_str!("snapshot_quality_baselines.tsv")
        .lines()
        .filter(|line| !line.starts_with('#') && !line.is_empty())
        .map(|line| {
            let fields: Vec<_> = line.split_whitespace().collect();
            assert_eq!(fields.len(), 5);
            (
                (fields[0], fields[1]),
                (
                    fields[2].parse::<u64>().unwrap(),
                    fields[3].parse::<f64>().unwrap(),
                    fields[4].parse::<f64>().unwrap(),
                ),
            )
        })
        .collect();
    assert_eq!(budgets.len(), 147, "complete reviewed baseline table");
    let mut visited = std::collections::BTreeSet::new();
    assert!(cases.iter().any(|c| c.choice.blend > 0.0));
    for pattern in ["binary_noise", "checker", "zone"] {
        let mut state = 0x9e37_79b9_u32;
        let mut bytes = Vec::with_capacity((SIDE * SIDE * 4) as usize);
        for y in 0..SIDE {
            for x in 0..SIDE {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let value = match pattern {
                    "binary_noise" => {
                        if state >> 31 == 0 {
                            0
                        } else {
                            255
                        }
                    }
                    "checker" => {
                        if (x + y) & 1 == 0 {
                            0
                        } else {
                            255
                        }
                    }
                    "zone" => {
                        let x = f64::from(x) + 0.5 - f64::from(SIDE) / 2.0;
                        let y = f64::from(y) + 0.5 - f64::from(SIDE) / 2.0;
                        (127.5
                            + 127.5
                                * (std::f64::consts::PI * (x * x + y * y)
                                    / (f64::from(SIDE) * 0.9))
                                    .cos())
                        .round() as u8
                    }
                    _ => unreachable!(),
                };
                bytes.extend_from_slice(&[value, value, value, 255]);
            }
        }
        let mut levels = vec![(bytes, logical)];
        while levels
            .last()
            .is_some_and(|(_, s)| s.width > 1 || s.height > 1)
        {
            let (bytes, size) = levels.last().unwrap();
            levels.push(halve(
                bytes,
                *size,
                1,
                StorageEncoding::EncodedSrgbPremultiplied,
            ));
        }
        let references: Vec<Vec<[f64; 4]>> = levels
            .iter()
            .map(|(bytes, _)| {
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|p| std::array::from_fn(|c| f64::from(p[c])))
                    .collect()
            })
            .collect();
        let mut errors = std::collections::BTreeMap::<String, (Errors, Errors)>::new();
        for c in &cases {
            let plan = crate::snapshot_stencil::boundary_plan(
                &c.polygon,
                crate::snapshot_stencil::Class::Area(c.choice),
                c.visible,
                [logical.width, logical.height],
                None,
                &mut crate::snapshot_stencil::Work::default(),
            )
            .expect("canonical finite quality plan");
            let actual = f64::from(
                crate::snapshot_stencil::sample_plan(&plan, &mut |level, x, y| {
                    let (bytes, size) = levels.get(level as usize)?;
                    if x < 0 || y < 0 || x >= i64::from(size.width) || y >= i64::from(size.height) {
                        return Some([0; 4]);
                    }
                    let at = (y as usize * size.width as usize + x as usize) * 4;
                    Some(bytes[at..at + 4].try_into().unwrap())
                })
                .expect("complete mip chain")[0],
            );
            let average = |level: u32| {
                let scale = f64::from(1_u32 << level);
                let (_, size) = &levels[level as usize];
                let polygon: Vec<_> = c
                    .polygon
                    .iter()
                    .map(|p| RefPoint {
                        x: f64::from(p[0]) / scale,
                        y: f64::from(p[1]) / scale,
                    })
                    .collect();
                polygon_average(
                    &references[level as usize],
                    size.width as usize,
                    size.height as usize,
                    &polygon,
                    Rect {
                        x0: 0.0,
                        y0: 0.0,
                        x1: f64::from(size.width),
                        y1: f64::from(size.height),
                    },
                    None,
                )[0] * f64::from(c.visible)
            };
            let reference = average(0);
            let model = c.model.map(|(level, blend)| {
                average(level) * (1.0 - blend)
                    + if blend == 0.0 {
                        0.0
                    } else {
                        average(level + 1) * blend
                    }
            });
            assert!(
                actual.is_finite() && reference.is_finite() && model.is_none_or(f64::is_finite),
                "{}",
                c.name
            );
            let scenario = c
                .name
                .split("/x")
                .next()
                .unwrap()
                .split("/r")
                .next()
                .unwrap();
            for key in [c.domain.to_owned(), format!("{}/{}", c.domain, scenario)] {
                let entry = errors.entry(key).or_default();
                entry.0.add((actual - reference).abs(), &c.name);
                if let Some(model) = model {
                    entry.1.add((model - reference).abs(), &c.name);
                }
            }
        }
        for (domain, (actual, model)) in errors {
            actual.report(pattern, &domain, "production_squared_mantissa");
            if model.count != 0 {
                model.report(pattern, &domain, "independent_mid_edge_svd_log2");
            }
            if domain.contains('/') {
                let &(count, maximum, rms) = budgets
                    .get(&(pattern, domain.as_str()))
                    .expect("every scenario needs an independently reviewed baseline");
                assert_eq!(actual.count, count, "scenario coverage {pattern}/{domain}");
                assert!(
                    actual.max <= maximum,
                    "quality max {pattern}/{domain}: {} > {maximum}",
                    actual.max
                );
                let actual_rms = (actual.sum2 / actual.count as f64).sqrt();
                assert!(
                    actual_rms <= rms,
                    "quality RMS {pattern}/{domain}: {actual_rms} > {rms}"
                );
                if pattern == "binary_noise" && domain.starts_with("model_geometry/") {
                    assert!(
                        actual.max <= 10.7 && actual_rms <= 4.0,
                        "original model sanity applies only to matched binary geometry"
                    );
                }
                visited.insert((pattern.to_owned(), domain));
            }
        }
    }
    assert_eq!(
        visited.len(),
        budgets.len(),
        "no calibrated scenario may silently vanish"
    );
}

// Independent curved-source-area oracle for vertical native0/254 stripes.
// Production geometry still comes from the GPU shader; this f64 real-function
// model measures corner-polygon approximation and is not a CPU shader surrogate.
#[expect(
    clippy::many_single_char_names,
    clippy::manual_midpoint,
    reason = "the independent curved-area integral uses conventional scalar variables and preserves calibrated bisection arithmetic"
)]
fn curved_stripe_average(
    phases: [f64; 4],
    curve: [f64; 2],
    x: [f64; 2],
    y: [f64; 2],
    tolerance: f64,
) -> [f64; 2] {
    let [stretch, travel, target, power] = phases;
    let q = stretch * power;
    let width = |v: f64| {
        let along = 1.0 - v;
        let bend = 3.0 * v * v * along * curve[0]
            + 3.0 * v * along * along * curve[1]
            + along * along * along;
        1.0 - stretch * bend * (1.0 - target)
    };
    let mapped_y = |v: f64| v + travel.powf(1.0 + q * v);
    let derivative = |v: f64| {
        if travel == 0.0 {
            1.0
        } else {
            1.0 + q * travel.ln() * travel.powf(1.0 + q * v)
        }
    };
    assert!(target > 0.0 && target <= 1.0 && y[0] >= 0.0 && y[1] <= 1.0);
    assert!(q < std::f64::consts::E && curve[0] <= curve[1]);
    // v' >=1-q/e>0. Ordered Bezier controls make width monotone.
    let root = |f: &dyn Fn(f64) -> f64, value: f64| {
        let (mut lo, mut hi) = (y[0], y[1]);
        for _ in 0..64 {
            let mid = (lo + hi) / 2.0;
            if f(mid) < value {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        (lo + hi) / 2.0
    };
    let mut cuts = vec![y[0], y[1]];
    for edge in 1..=64 {
        for endpoint in x {
            let value = endpoint / f64::from(edge);
            if value > width(y[0]) && value < width(y[1]) {
                cuts.push(root(&width, value));
            }
        }
    }
    if mapped_y(y[0]) < 1.0 && mapped_y(y[1]) > 1.0 {
        cuts.push(root(&mapped_y, 1.0));
    }
    cuts.sort_by(f64::total_cmp);
    cuts.dedup();
    let mut mass = [0.0; 3];
    for interval in cuts.windows(2) {
        let inside_y = mapped_y((interval[0] + interval[1]) / 2.0) <= 1.0;
        for (channel, channel_mass) in mass.iter_mut().enumerate() {
            let integrand = |v: f64| {
                let w = width(v);
                let (a, b) = (x[0] / w, x[1] / w);
                let overlap = if channel == 2 {
                    b - a
                } else if !inside_y {
                    0.0
                } else if channel == 1 {
                    (b.min(64.0) - a.max(0.0)).max(0.0)
                } else {
                    (1..64)
                        .step_by(2)
                        .map(|edge| (b.min(f64::from(edge + 1)) - a.max(f64::from(edge))).max(0.0))
                        .sum()
                };
                overlap * derivative(v)
            };
            *channel_mass += stripe_integral(
                &integrand,
                interval[0],
                interval[1],
                tolerance / cuts.len() as f64,
                24,
            );
        }
    }
    assert!(mass[2] > 0.0);
    [254.0 * mass[0] / mass[2], 255.0 * mass[1] / mass[2]]
}

#[expect(
    clippy::manual_midpoint,
    reason = "the independent adaptive Simpson reference retains its authored midpoint operation order"
)]
fn stripe_integral(f: &impl Fn(f64) -> f64, a: f64, b: f64, tolerance: f64, depth: u32) -> f64 {
    let mid = (a + b) / 2.0;
    let (fa, fm, fb) = (f(a), f(mid), f(b));
    let coarse = (b - a) * (fa + 4.0 * fm + fb) / 6.0;
    let fine =
        (b - a) * (fa + 4.0 * f((a + mid) / 2.0) + 2.0 * fm + 4.0 * f((mid + b) / 2.0) + fb) / 12.0;
    if (fine - coarse).abs() <= 15.0 * tolerance {
        fine + (fine - coarse) / 15.0
    } else {
        assert!(depth > 0, "curved-area quadrature did not converge");
        stripe_integral(f, a, mid, tolerance / 2.0, depth - 1)
            + stripe_integral(f, mid, b, tolerance / 2.0, depth - 1)
    }
}

#[test]
fn curved_stripe_oracle_retains_rectangle_and_transparent_exterior_mass() {
    let travel = f64::from(0.411_764_68_f32);
    for phases in [
        [1.0, travel, 1.0, 2.0],
        [0.5, 0.0, 1.0, 2.7],
        [1.0, 0.25, 1.0, 0.0],
    ] {
        for (x, expected) in [([8.0, 12.0], [127.0, 255.0]), ([62.0, 66.0], [63.5, 127.5])] {
            let actual = curved_stripe_average(phases, [0.0, 1.0], x, [0.125, 0.1875], 1e-11);
            for channel in 0..2 {
                assert!((actual[channel] - expected[channel]).abs() < 1e-7);
            }
        }
    }
}

/// Report first: no general nonlinear quality budget has been approved.
/// Exact backend/partition checks elsewhere must never use these errors.
#[test]
#[ignore = "needs a GPU adapter; report-first nonlinear quality calibration"]
#[cfg(feature = "wgpu")]
fn nonlinear_shader_footprints_against_independent_curved_source_area() {
    nonlinear_shader_study(false);
}

#[test]
#[ignore = "needs a GPU adapter; report-first dyadic geometry measurement"]
#[cfg(feature = "wgpu")]
fn nonlinear_shader_dyadic_subdivision_against_curved_source_area() {
    nonlinear_shader_study(true);
}

#[cfg(feature = "wgpu")]
#[expect(
    clippy::many_single_char_names,
    clippy::too_many_lines,
    reason = "the sequential nonlinear study keeps actual GPU geometry, independent curved-area formulas, and timing observations on the same complete case matrix"
)]
fn nonlinear_shader_study(subdivide: bool) {
    use crate::snapshot_footprint_gpu::{Key, Mapping, Pipeline};
    use bytemuck::Zeroable as _;
    use iced_core::{Font, Pixels, Rectangle, renderer::Headless};
    let renderer = iced_test::futures::futures::executor::block_on(
        <crate::Renderer as Headless>::new(Font::DEFAULT, Pixels(16.0), Some("wgpu")),
    )
    .expect("GPU adapter");
    let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
    let pipeline = Pipeline::new(&gpu.device);
    let perimeter_probe = subdivide.then(|| perimeter_probe::Probe::new(&gpu.device));
    let logical = Size::new(64, 64);
    let bytes: Vec<u8> = (0..64 * 64)
        .flat_map(|i| {
            let v = if i % 2 == 0 { 0 } else { 254 };
            [v, v, v, 255]
        })
        .collect();
    let reference: Vec<_> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|p| (*p).map(f64::from))
        .collect();
    let mut levels = vec![(bytes, logical)];
    while levels.last().unwrap().1.width > 1 {
        let (bytes, size) = levels.last().unwrap();
        levels.push(halve(
            bytes,
            *size,
            1,
            StorageEncoding::EncodedSrgbPremultiplied,
        ));
    }
    let mut cases = 0;
    let mut selections = std::collections::BTreeMap::<(u32, bool), usize>::new();
    // Authored progress/shape values go through the actual uniform builder.
    // Include no travel, late collapse, flat neck and positive narrow width.
    for (progress, target, power, curve_in, curve_out) in [
        (0.5, 0.25, 2.0, 0.0, 1.0),
        (0.5, 0.5, 2.0, 0.0, 1.0),
        (0.5, 0.75, 2.0, 0.0, 1.0),
        (0.85, 0.01, 0.0, 0.0, 1.0),
        (0.5, 0.01, 2.7, 1.0, 1.0),
        (0.25, 0.25, 1.0, 0.25, 0.75),
        (0.1, 0.01, 2.7, 0.0, 1.0),
        (0.65, 0.5, 0.0, 0.25, 0.75),
    ] {
        for step in [4, 16] {
            let read = crate::read::ReadMap::new(
                crate::read::Map64([
                    1.0 / f64::from(step),
                    0.0,
                    0.0,
                    0.0,
                    1.0 / f64::from(step),
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                ]),
                Rectangle::with_size(Size::new(64.0, 64.0)),
                (64.0, 64.0),
            )
            .unwrap();
            let scenario = format!(
                "p{progress}/width{target}/power{power}/curve{curve_in},{curve_out}/step{step}"
            );
            let mut mapping = Mapping::zeroed();
            mapping.domain = [0.0, 0.0, 64.0, 64.0];
            mapping.flags = [1, 0, 1, 0];
            let bounds = Rectangle::with_size(Size::new(64.0, 64.0));
            mapping.warp = crate::composite::Frame::new(
                bounds,
                bounds,
                iced_core::border::Radius::default(),
                1.0 / step as f32,
            )
            .warp_uniform(crate::warp::Warp::Genie(crate::warp::Genie::new(
                progress,
                crate::warp::GenieShape {
                    target_width: target,
                    stretch_power: power,
                    curve_in,
                    curve_out,
                    ..Default::default()
                },
            )));
            let phases = mapping.warp.phases.map(f64::from);
            let curve = [
                f64::from(mapping.warp.curve[0]),
                f64::from(mapping.warp.curve[1]),
            ];
            let positions = if step == 4 {
                [1, 4, 8, 12]
            } else {
                [0, 1, 2, 3]
            };
            let mut errors = std::collections::BTreeMap::<String, (Errors, Errors)>::new();
            for py in positions {
                for px in positions {
                    let started = std::time::Instant::now();
                    let actual = pipeline.run(
                        &gpu.device,
                        &gpu.queue,
                        Key {
                            read,
                            mapping,
                            origin: (px, py),
                            size: Size::new(1, 1),
                        },
                    );
                    let footprint = actual.at(0, 0).expect("finite mapped footprint");
                    assert_eq!(footprint.domain, crate::read::AreaDomain::Finite);
                    assert_eq!(footprint.visible_fraction, 1.0);
                    let polygon: Vec<_> = footprint
                        .points
                        .iter()
                        .map(|p| RefPoint {
                            x: f64::from(p[0]),
                            y: f64::from(p[1]),
                        })
                        .collect();
                    let polygon_mean = polygon_average(
                        &reference,
                        64,
                        64,
                        &polygon,
                        Rect {
                            x0: 0.0,
                            y0: 0.0,
                            x1: 64.0,
                            y1: 64.0,
                        },
                        None,
                    );
                    let FootprintLevels::Minified(choice) =
                        choose_metrics(footprint.sum, footprint.det2)
                    else {
                        panic!("minifying fixture");
                    };
                    *selections
                        .entry((choice.level, choice.blend > 0.0))
                        .or_default() += 1;
                    let sampled =
                        sample_polygon(&footprint.points, choice, logical, None, |level, x, y| {
                            let (bytes, size) = levels.get(level as usize)?;
                            if x < 0
                                || y < 0
                                || x >= i64::from(size.width)
                                || y >= i64::from(size.height)
                            {
                                return Some([0; 4]);
                            }
                            let at = (y as usize * size.width as usize + x as usize) * 4;
                            Some(bytes[at..at + 4].try_into().unwrap())
                        })
                        .expect("complete native source levels");
                    let x = [f64::from(px * step), f64::from((px + 1) * step)];
                    let y = [
                        f64::from(py * step) / 64.0,
                        f64::from((py + 1) * step) / 64.0,
                    ];
                    let oracle = curved_stripe_average(phases, curve, x, y, 1e-11);
                    let coarse = curved_stripe_average(phases, curve, x, y, 1e-8);
                    if subdivide {
                        // Independent f64 signed mass of convex fan triangles,
                        // allowing the complete perimeter to be concave. This
                        // measures geometry only, not canonical f32 K2 rounding.
                        let integrate = |poly: &[RefPoint]| {
                            let mut mass = [0.0; 4];
                            let mut area = 0.0;
                            for i in 1..poly.len() - 1 {
                                let tri = [poly[0], poly[i], poly[i + 1]];
                                let signed = ((tri[1].x - tri[0].x) * (tri[2].y - tri[0].y)
                                    - (tri[1].y - tri[0].y) * (tri[2].x - tri[0].x))
                                    * 0.5;
                                if signed == 0.0 {
                                    continue;
                                }
                                let mean = polygon_average(
                                    &reference,
                                    64,
                                    64,
                                    &tri,
                                    Rect {
                                        x0: 0.0,
                                        y0: 0.0,
                                        x1: 64.0,
                                        y1: 64.0,
                                    },
                                    None,
                                );
                                for c in 0..4 {
                                    mass[c] += signed * mean[c];
                                }
                                area += signed;
                            }
                            (mass, area)
                        };
                        for n in [1_u32, 2, 4, 8] {
                            let sub_started = std::time::Instant::now();
                            let sub_read = crate::read::ReadMap::new(
                                crate::read::Map64([
                                    f64::from(n) / f64::from(step),
                                    0.0,
                                    0.0,
                                    0.0,
                                    f64::from(n) / f64::from(step),
                                    0.0,
                                    0.0,
                                    0.0,
                                    1.0,
                                ]),
                                bounds,
                                (64.0, 64.0),
                            )
                            .unwrap();
                            let sub = pipeline.run(
                                &gpu.device,
                                &gpu.queue,
                                Key {
                                    read: sub_read,
                                    mapping,
                                    origin: (
                                        px * i32::try_from(n).unwrap(),
                                        py * i32::try_from(n).unwrap(),
                                    ),
                                    size: Size::new(n, n),
                                },
                            );
                            let gpu_us = sub_started.elapsed().as_micros();
                            let mut grid = vec![None; ((n + 1) * (n + 1)) as usize];
                            let mut mass = [0.0; 4];
                            let mut area = 0.0;
                            for sy in 0..n {
                                for sx in 0..n {
                                    let piece = sub.at(sx, sy).expect("finite subdivision");
                                    assert_eq!(piece.domain, crate::read::AreaDomain::Finite);
                                    assert_eq!(piece.points.len(), 4);
                                    let p: Vec<_> = piece
                                        .points
                                        .iter()
                                        .map(|p| RefPoint {
                                            x: f64::from(p[0]),
                                            y: f64::from(p[1]),
                                        })
                                        .collect();
                                    for (i, (dx, dy)) in
                                        [(0, 0), (1, 0), (1, 1), (0, 1)].into_iter().enumerate()
                                    {
                                        let index = ((sy + dy) * (n + 1) + sx + dx) as usize;
                                        let value = piece.points[i];
                                        if let Some(previous) = grid[index] {
                                            assert_eq!(
                                                previous, value,
                                                "canonical shared GPU vertex"
                                            );
                                        } else {
                                            grid[index] = Some(value);
                                        }
                                    }
                                    let (m, a) = integrate(&p);
                                    assert!(a > 0.0, "fixture must preserve winding");
                                    area += a;
                                    for c in 0..4 {
                                        mass[c] += m[c];
                                    }
                                }
                            }
                            let point = |gx: u32, gy: u32| {
                                let p = grid[(gy * (n + 1) + gx) as usize].unwrap();
                                RefPoint {
                                    x: f64::from(p[0]),
                                    y: f64::from(p[1]),
                                }
                            };
                            let mut perimeter = Vec::new();
                            for gx in 0..n {
                                perimeter.push(point(gx, 0));
                            }
                            for gy in 0..n {
                                perimeter.push(point(n, gy));
                            }
                            for gx in (1..=n).rev() {
                                perimeter.push(point(gx, n));
                            }
                            for gy in (1..=n).rev() {
                                perimeter.push(point(0, gy));
                            }
                            let (boundary_mass, boundary_area) = integrate(&perimeter);
                            assert!(boundary_area > 0.0);
                            for (slot, c) in [(0, 0), (1, 3)] {
                                let grid_mean = mass[c] / area;
                                let boundary_mean = boundary_mass[c] / boundary_area;
                                assert!(
                                    (grid_mean - boundary_mean).abs() < 1e-7,
                                    "shared injective grid/perimeter signed mass mismatch"
                                );
                                if n == 1 {
                                    assert!((grid_mean - polygon_mean[c]).abs() < 1e-7);
                                }
                                eprintln!(
                                    "DYADIC {scenario}/x{px}/y{py} n={n} channel={c} curved={:.9} grid={grid_mean:.9} perimeter={boundary_mean:.9} error={:.9} gpu_us={gpu_us} total_us={} unique_grid_vertices={} perimeter_vertices={} evaluated_corners={}",
                                    oracle[slot],
                                    (grid_mean - oracle[slot]).abs(),
                                    sub_started.elapsed().as_micros(),
                                    (n + 1) * (n + 1),
                                    4 * n,
                                    4 * n * n
                                );
                            }
                        }
                        let probe = perimeter_probe.as_ref().unwrap();
                        let perimeter = probe.run(
                            &gpu.device,
                            &gpu.queue,
                            read,
                            mapping,
                            (px, py),
                            Size::new(1, 1),
                            16,
                            1,
                        );
                        assert_eq!(perimeter.len(), 64);
                        let polygon16: Vec<_> = perimeter
                            .iter()
                            .map(|p| {
                                assert_eq!(p[2], 1.0, "fixture has no second colour map");
                                assert!(p[3] > 0.0);
                                RefPoint {
                                    x: f64::from(p[0]),
                                    y: f64::from(p[1]),
                                }
                            })
                            .collect();
                        for i in 0..4 {
                            assert_eq!(
                                &perimeter[i * 16][..2],
                                &footprint.points[i],
                                "perimeter retains actual approved corner operands"
                            );
                        }
                        let (mass16, area16) = integrate(&polygon16);
                        assert!(area16 > 0.0, "perimeter winding");
                        let mut production_windows = 0;
                        pipeline.run_curved_windows(
                            &gpu.device,
                            &gpu.queue,
                            Key {
                                read,
                                mapping,
                                origin: (px, py),
                                size: Size::new(1, 1),
                            },
                            |window| {
                                production_windows += 1;
                                assert_eq!(
                                    window.polygons[0].sum.to_bits(),
                                    footprint.sum.to_bits()
                                );
                                assert_eq!(
                                    window.polygons[0].det2.to_bits(),
                                    footprint.det2.to_bits()
                                );
                                if let Some((boundary, points)) = window.boundary_at(0, 0) {
                                    assert_eq!(boundary.domain, 0);
                                    assert_eq!(boundary.visible_fraction, 1.0);
                                    assert_eq!(points.len(), 64);
                                    for (got, want) in points.iter().zip(&perimeter) {
                                        assert_eq!(
                                            got.as_slice(),
                                            &want[..2],
                                            "production actual GPU perimeter operands"
                                        );
                                    }
                                } else {
                                    for c in [0, 3] {
                                        assert!(
                                            (mass16[c] / area16 - polygon_mean[c]).abs() < 1e-7,
                                            "cheap affine path retains exact geometry"
                                        );
                                    }
                                }
                            },
                        );
                        assert_eq!(production_windows, 1);
                        for (slot, c) in [(0, 0), (1, 3)] {
                            let value = mass16[c] / area16;
                            assert!(
                                (value - oracle[slot]).abs() <= 0.25,
                                "scoped n16 geometry quality {scenario}/x{px}/y{py}/channel{c}"
                            );
                            eprintln!(
                                "PERIMETER16 {scenario}/x{px}/y{py} channel={c} choice={choice:?} curved={:.9} mean={value:.9} error={:.9} evaluated_vertices=64",
                                oracle[slot],
                                (value - oracle[slot]).abs()
                            );
                        }
                        // Two representative shapes, including the narrow-neck
                        // worst configuration. One large readback after repeated
                        // dispatches; timestamp availability is explicitly logged.
                        if cases == 0 || cases == 128 {
                            let (timing_device, timing_queue) =
                                perimeter_probe::measurement_device();
                            let timing_probe = perimeter_probe::Probe::new(&timing_device);
                            let batch_read = crate::read::ReadMap::new(
                                crate::read::Map64([2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0]),
                                bounds,
                                (64.0, 64.0),
                            )
                            .unwrap();
                            for n in [1_u32, 16] {
                                let batch = timing_probe.run(
                                    &timing_device,
                                    &timing_queue,
                                    batch_read,
                                    mapping,
                                    (0, 0),
                                    Size::new(128, 128),
                                    n,
                                    8,
                                );
                                let stride = (4 * n) as usize;
                                for by in 0..128_usize {
                                    for bx in 0..128_usize {
                                        let at = (by * 128 + bx) * stride;
                                        for j in 0..n as usize {
                                            if bx + 1 < 128 {
                                                let next = (by * 128 + bx + 1) * stride;
                                                let opposite = if j == 0 { 0 } else { stride - j };
                                                assert_eq!(
                                                    batch[at + n as usize + j],
                                                    batch[next + opposite],
                                                    "shared vertical perimeter edge"
                                                );
                                            }
                                            if by + 1 < 128 {
                                                let below = ((by + 1) * 128 + bx) * stride;
                                                assert_eq!(
                                                    batch[at + 2 * n as usize + j],
                                                    batch[below + n as usize - j],
                                                    "shared horizontal perimeter edge"
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    let name = format!("{scenario}/x{px}/y{py}");
                    let domain = if oracle[1] < 255.0 - 1e-7 {
                        "native_exterior"
                    } else {
                        "interior"
                    };
                    for (slot, channel) in [(0, 0), (1, 3)] {
                        assert!(
                            (oracle[slot] - coarse[slot]).abs() < 1e-5,
                            "quadrature convergence {name}"
                        );
                        let entry = errors
                            .entry(format!("{domain}/channel{channel}"))
                            .or_default();
                        entry
                            .0
                            .add((polygon_mean[channel] - oracle[slot]).abs(), &name);
                        entry
                            .1
                            .add((f64::from(sampled[channel]) - oracle[slot]).abs(), &name);
                        eprintln!(
                            "NONLINEAR {name} domain={domain} channel={channel} choice={choice:?} curved={:.9} polygon={:.9} k2={:.9} convergence={:.12}",
                            oracle[slot],
                            polygon_mean[channel],
                            sampled[channel],
                            (oracle[slot] - coarse[slot]).abs()
                        );
                    }
                    eprintln!(
                        "NONLINEAR_COST {name} elapsed_us={}",
                        started.elapsed().as_micros()
                    );
                    cases += 1;
                }
            }
            for (domain, (geometry, combined)) in errors {
                geometry.report(
                    "native0_254_stripes",
                    &format!("{scenario}/{domain}"),
                    "gpu_corner_polygon_vs_curved_area",
                );
                combined.report(
                    "native0_254_stripes",
                    &format!("{scenario}/{domain}"),
                    "gpu_polygon_plus_k2_vs_curved_area",
                );
            }
        }
    }
    eprintln!("NONLINEAR_SELECTIONS {selections:?}");
    assert_eq!(cases, 256);
    assert!(
        selections
            .keys()
            .any(|(level, blended)| *level > 0 && *blended),
        "representative study must include blended positive mip levels"
    );
}
