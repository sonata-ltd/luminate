use super::*;

const I: Mat = [
    1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
];

fn translate(x: f32, y: f32) -> Mat {
    let mut m = I;
    m[12] = x;
    m[13] = y;
    m
}

fn q(n: i64, d: i64) -> Q {
    Q::new(n.into(), d.into())
}

/// The f64 table the blend builds today (`blend.rs` `Tables::new`).
fn f64_table() -> ([u32; 256], [u32; 256]) {
    let decode = |e: f64| {
        if e <= 0.040_45 {
            e / 12.92
        } else {
            ((e + 0.055) / 1.055).powf(2.4)
        }
    };
    let mut linear = [0; 256];
    let mut midpoint = [u32::MAX; 256];
    for k in 0..256 {
        linear[k] = (decode(k as f64 / 255.0) * 16_777_216.0).round() as u32;
    }
    for k in 0..255 {
        midpoint[k] = (decode((k as f64 + 0.5) / 255.0) * 16_777_216.0).ceil() as u32;
    }
    (linear, midpoint)
}

#[test]
fn the_exact_table_is_the_f64_table_and_has_the_documented_endpoints() {
    let (linear, midpoint) = table_v1();
    let (fl, fm) = f64_table();
    assert_eq!(*linear, fl);
    assert_eq!(*midpoint, fm);
    assert_eq!((linear[0], linear[255]), (0, 1 << 24));
    assert_eq!((midpoint[0], midpoint[254]), (2547, 16_702_478));
    for k in 0..255 {
        assert!(
            linear[k] < midpoint[k] && midpoint[k] <= linear[k + 1],
            "{k}"
        );
    }
    for k in 0..=255_u8 {
        let v = Q::new(
            i64::from(linear[usize::from(k)]).into(),
            (1_i64 << 24).into(),
        );
        assert_eq!(nearest_linear(&v), k, "round trip {k}");
    }
}

/// Prints the table as Rust source (for committing it in the renderer).
#[test]
#[ignore = "prints the table"]
fn dump_table() {
    let (linear, midpoint) = table_v1();
    println!("LINEAR {linear:?}");
    println!("MIDPOINT {midpoint:?}");
}

#[test]
fn thresholds_go_up() {
    let (_, midpoint) = table_v1();
    for k in 0..255_usize {
        let m = i64::from(midpoint[k]);
        let at = |n: i64| nearest_linear(&Q::new(n.into(), (1_i64 << 24).into()));
        assert_eq!(usize::from(at(m)), k + 1, "at {k}");
        assert_eq!(usize::from(at(m - 1)), k, "below {k}");
    }
    assert_eq!(nearest_255(&q(1, 510)), 1);
    assert_eq!(nearest_255(&(q(1, 510) - q(1, 1 << 40))), 0);
}

#[test]
fn the_cap_matches_d85s_known_values() {
    assert_eq!(
        (cap_linear(0), cap_linear(1), cap_linear(2), cap_linear(255)),
        (0, 12, 21, 255)
    );
    assert_eq!(cap_linear(223), 240);
}

#[test]
fn an_axis_aligned_half_pixel_is_exactly_half() {
    let p = Plane::new(I, [0.0, 0.0, 10.5, 10.0]);
    let (lo, hi) = coverage(&p, 1.0, 10, 3, 0).unwrap();
    assert_eq!((lo.clone(), hi), (q(1, 2), q(1, 2)));
    let (lo, _) = coverage(&p, 1.0, 9, 3, 0).unwrap();
    assert_eq!(lo, q(1, 1));
    let (lo, _) = coverage(&p, 1.0, 11, 3, 0).unwrap();
    assert_eq!(lo, q(0, 1));
}

#[test]
fn a_scaled_plane_covers_by_device_area() {
    let p = Plane::new(translate(0.25, 0.0), [0.0, 0.0, 1.0, 1.0]);
    // scale 2: device box [0.5, 2.5] x [0, 2]
    let (lo, hi) = coverage(&p, 2.0, 0, 0, 0).unwrap();
    assert_eq!((lo, hi), (q(1, 2), q(1, 2)));
}

#[test]
fn a_disc_encloses_pi_r_squared() {
    // A 4x4 box with radius 2 everywhere: a disc of area 4π over 16 pixels.
    let mut p = Plane::new(I, [0.0, 0.0, 4.0, 4.0]);
    p.radii = [[2.0, 2.0]; 4];
    let (mut lo, mut hi) = (Q::zero(), Q::zero());
    for y in 0..4 {
        for x in 0..4 {
            let (l, h) = coverage(&p, 1.0, x, y, 8).unwrap();
            lo += l;
            hi += h;
        }
    }
    let pi4 = 4.0 * std::f64::consts::PI;
    assert!(lo.to_f64().unwrap() <= pi4 && pi4 <= hi.to_f64().unwrap());
    assert!((hi - lo).to_f64().unwrap() < 1e-3);
}

#[test]
fn complementary_siblings_leave_no_seam() {
    // Two opaque halves meeting at x = 0.3 inside one pixel: the pixel is
    // exactly the colour, no seam (one rounding over the partition).
    let left = Plane::new(I, [0.0, 0.0, 0.3, 1.0]);
    let right = Plane::new(translate(0.3, 0.0), [0.0, 0.0, 0.7, 1.0]);
    let red = [1.0, 0.0, 0.0, 1.0];
    let run = Run {
        scale: 1.0,
        elements: vec![
            Element {
                plane: left,
                sample: red,
                op: Op::Over,
            },
            Element {
                plane: right,
                sample: red,
                op: Op::Over,
            },
        ],
        destination: [0.0; 4],
    };
    let v = exact_value(&run, 0, 0).unwrap().unwrap();
    // 0.3 in f32 is not 3/10, but the two halves still meet exactly.
    assert_eq!(v[3], Q::one());
    assert_eq!(
        pixel(&run, Space::Encoded, 0, 0, 0).unwrap(),
        Decision::Byte([255, 0, 0, 255])
    );
}

#[test]
fn translucent_stack_rounds_once() {
    let full = Plane::new(I, [0.0, 0.0, 1.0, 1.0]);
    let half = [0.5, 0.0, 0.0, 0.5];
    let run = Run {
        scale: 1.0,
        elements: vec![
            Element {
                plane: full.clone(),
                sample: half,
                op: Op::Over,
            },
            Element {
                plane: full,
                sample: half,
                op: Op::Over,
            },
        ],
        destination: [0.0; 4],
    };
    let v = exact_value(&run, 0, 0).unwrap().unwrap();
    assert_eq!(v[3], q(3, 4));
    assert_eq!(v[0], q(3, 4));
}

#[test]
fn replace_does_not_count_the_backdrop_twice() {
    let full = Plane::new(I, [0.0, 0.0, 1.0, 1.0]);
    let run = Run {
        scale: 1.0,
        elements: vec![Element {
            plane: full,
            sample: [0.0, 0.0, 1.0, 1.0],
            op: Op::Replace { opacity: 0.5 },
        }],
        destination: [1.0, 0.0, 0.0, 1.0],
    };
    let v = exact_value(&run, 0, 0).unwrap().unwrap();
    assert_eq!(v, [q(1, 2), q(0, 1), q(1, 2), q(1, 1)]);
}

fn rot_y(m: Mat, c: f32, s: f32) -> Mat {
    // m · rotateY(θ) for column-major m, given cos and sin
    let mut r = I;
    r[0] = c;
    r[2] = -s;
    r[8] = s;
    r[10] = c;
    mul(&m, &r)
}

fn mul(a: &Mat, b: &Mat) -> Mat {
    let mut out = [0.0_f32; 16];
    for col in 0..4 {
        for row in 0..4 {
            let mut s = 0.0;
            for k in 0..4 {
                s += a[k * 4 + row] * b[col * 4 + k];
            }
            out[col * 4 + row] = s;
        }
    }
    out
}

#[test]
fn crossing_planes_split_the_pixel_by_depth() {
    // Plane A flat at z = 0 (red), plane B turned about the y axis through
    // x = 0.5 (blue): B is in front for x < 0.5 (z = −(x − 0.5)·sin·…).
    let a = Plane::new(translate(-10.0, -10.0), [0.0, 0.0, 20.0, 20.0]);
    let b_matrix = mul(&translate(0.5, 0.0), &rot_y(translate(0.0, 0.0), 0.5, 0.75));
    let b = Plane::new(
        mul(&b_matrix, &translate(-10.0, -10.0)),
        [0.0, 0.0, 20.0, 20.0],
    );
    let run = Run {
        scale: 1.0,
        elements: vec![
            Element {
                plane: a,
                sample: [1.0, 0.0, 0.0, 1.0],
                op: Op::Over,
            },
            Element {
                plane: b,
                sample: [0.0, 0.0, 1.0, 1.0],
                op: Op::Over,
            },
        ],
        destination: [0.0; 4],
    };
    let v = exact_value(&run, 0, 0).unwrap().unwrap();
    // Exactly half red, half blue: the crossing is the line x = 0.5.
    assert_eq!(v[0], q(1, 2));
    assert_eq!(v[2], q(1, 2));
    assert_eq!(v[3], q(1, 1));
}

#[test]
fn coplanar_supports_tie_by_painting_order() {
    let a = Plane::new(I, [0.0, 0.0, 1.0, 1.0]);
    let mut b = Plane::new(translate(0.25, 0.0), [0.0, 0.0, 1.0, 1.0]);
    b.support = I;
    assert!(same_plane(&a.support, &b.support));
    assert!(same_plane(&I, &translate(3.0, 4.0)));
    let tilted = rot_y(I, 0.6, 0.8);
    assert!(!same_plane(&I, &tilted));
    let planes = [a, b];
    assert_eq!(front_most(&planes, 1.0, 0.5, 0.5).unwrap(), Some(1));
    assert_eq!(front_most(&planes, 1.0, 0.1, 0.5).unwrap(), Some(0));
}

#[test]
fn a_rounded_corner_pixel_decides_by_refinement() {
    let mut p = Plane::new(I, [0.0, 0.0, 10.0, 10.0]);
    p.radii = [[4.0, 4.0]; 4];
    let run = Run {
        scale: 1.0,
        elements: vec![Element {
            plane: p,
            sample: [1.0, 1.0, 1.0, 1.0],
            op: Op::Over,
        }],
        destination: [0.0; 4],
    };
    // pixel (0, 1) is crossed by the top-left arc
    let d = pixel(&run, Space::Encoded, 0, 1, 30).unwrap();
    // The covered area of [0,1]x[1,2] outside a radius-4 circle about (4,4):
    // x ∈ [0,1], y ≥ 4 − sqrt(16 − (x−4)²): computed by f64 quadrature.
    let n = 200_000;
    let mut area = 0.0;
    for i in 0..n {
        let x = (i as f64 + 0.5) / n as f64;
        let top = 4.0 - (16.0 - (x - 4.0) * (x - 4.0)).sqrt();
        area += (2.0 - top.max(1.0)).clamp(0.0, 1.0) / n as f64;
    }
    let want = (area * 255.0 + 0.5).floor() as u8;
    assert_eq!(d, Decision::Byte([want, want, want, want]), "area {area}");
}
