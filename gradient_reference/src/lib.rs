//! An independent `f64` reference for CSS gradients, used by luminate's
//! tests to measure the production code (`iced_animate::gradient`, its
//! `f32` CPU path and its GPU shader) against something that shares none
//! of its code.
//!
//! Written from the CSS texts directly — Images 3 §3.1–3.3 and §3.4,
//! Images 4 §3.2.2, §3.3 and §3.5, Color 4 §13, §14.2.6 and the §19 sample
//! code — and deliberately unlike the production code: no segments, no
//! prefix integrals, no footprint model. A point's colour is computed from
//! the stop list each time, and a pixel's value is the adaptive cubature of
//! the point colour times the painted shape's indicator over the pixel
//! square (a box filter), refined until it converges.
//!
//! It covers what the evidence tests use: linear (angle or corner),
//! radial (circle and ellipse, extents and explicit sizes, degenerate
//! rules), conic, repeating, hints, and interpolation in srgb,
//! srgb-linear, oklab, oklch (four hue methods), lab, lch, hsl and
//! display-p3, with missing components.

// Test-only code transliterated from the CSS texts: their names, their
// literal constants (unseparated, at the spec's precision) and their loops.
#![allow(
    missing_docs,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::unreadable_literal,
    clippy::excessive_precision,
    clippy::needless_range_loop,
    clippy::cast_possible_wrap,
    clippy::missing_panics_doc,
    clippy::must_use_candidate,
    clippy::manual_midpoint,
    clippy::cast_lossless,
    clippy::manual_clamp
)]

pub mod exact;
pub mod mix;
pub mod snapshot;
pub mod storage;

/// A colour space.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Space {
    Srgb,
    SrgbLinear,
    DisplayP3,
    Oklab,
    Oklch,
    Lab,
    Lch,
    Hsl,
}

/// A hue method (Color 4 §13.6).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Hue {
    Shorter,
    Longer,
    Increasing,
    Decreasing,
}

/// A colour: components and alpha, `None` for `none`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Colour {
    pub space: Space,
    pub c: [Option<f64>; 3],
    pub alpha: Option<f64>,
    pub legacy: bool,
}

impl Colour {
    /// A legacy sRGB colour (`rgb()`).
    #[must_use]
    pub fn rgb(r: f64, g: f64, b: f64, a: f64) -> Self {
        Self {
            space: Space::Srgb,
            c: [Some(r), Some(g), Some(b)],
            alpha: Some(a),
            legacy: true,
        }
    }

    /// A colour of `space`.
    #[must_use]
    pub fn of(space: Space, c: [Option<f64>; 3], alpha: f64) -> Self {
        Self {
            space,
            c,
            alpha: Some(alpha),
            legacy: false,
        }
    }
}

/// A position on the line: pixels (degrees, conic) plus a fraction.
pub type At = (f64, f64);

/// A stop list entry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Item {
    Stop(Colour, Option<At>),
    Hint(At),
}

/// A radial size.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Size {
    ClosestSide,
    ClosestCorner,
    FarthestSide,
    FarthestCorner,
    /// Explicit radii in px.
    Explicit(f64, f64),
}

/// A gradient's geometry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Shape {
    /// An angle in degrees (0 up, clockwise).
    Linear(f64),
    /// `to top right` etc.: (right?, top?).
    LinearCorner {
        right: bool,
        top: bool,
    },
    Radial {
        circle: bool,
        size: Size,
        /// Centre, as (px, fraction) per axis.
        x: At,
        y: At,
    },
    Conic {
        from: f64,
        x: At,
        y: At,
    },
}

/// A gradient.
#[derive(Debug, Clone, PartialEq)]
pub struct Spec {
    pub shape: Shape,
    pub items: Vec<Item>,
    /// `None`: CSS's default (sRGB for all-legacy, else Oklab).
    pub space: Option<(Space, Hue)>,
    pub repeating: bool,
}

// ---- colour (Color 4 §19 sample code, f64) --------------------------------

fn mul(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|i| m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2])
}

fn lin_srgb(v: f64) -> f64 {
    let a = v.abs();
    if a <= 0.04045 {
        v / 12.92
    } else {
        v.signum() * ((a + 0.055) / 1.055).powf(2.4)
    }
}

fn gam_srgb(v: f64) -> f64 {
    let a = v.abs();
    if a > 0.0031308 {
        v.signum() * (1.055 * a.powf(1.0 / 2.4) - 0.055)
    } else {
        12.92 * v
    }
}

const SRGB_XYZ: [[f64; 3]; 3] = [
    [506752.0 / 1228815.0, 87881.0 / 245763.0, 12673.0 / 70218.0],
    [87098.0 / 409605.0, 175762.0 / 245763.0, 12673.0 / 175545.0],
    [7918.0 / 409605.0, 87881.0 / 737289.0, 1001167.0 / 1053270.0],
];
const XYZ_SRGB: [[f64; 3]; 3] = [
    [12831.0 / 3959.0, -329.0 / 214.0, -1974.0 / 3959.0],
    [
        -851781.0 / 878810.0,
        1648619.0 / 878810.0,
        36519.0 / 878810.0,
    ],
    [705.0 / 12673.0, -2585.0 / 12673.0, 705.0 / 667.0],
];
const P3_XYZ: [[f64; 3]; 3] = [
    [
        608311.0 / 1250200.0,
        189793.0 / 714400.0,
        198249.0 / 1000160.0,
    ],
    [
        35783.0 / 156275.0,
        247089.0 / 357200.0,
        198249.0 / 2500400.0,
    ],
    [0.0, 32229.0 / 714400.0, 5220557.0 / 5000800.0],
];
const XYZ_P3: [[f64; 3]; 3] = [
    [
        446124.0 / 178915.0,
        -333277.0 / 357830.0,
        -72051.0 / 178915.0,
    ],
    [-14852.0 / 17905.0, 63121.0 / 35810.0, 423.0 / 17905.0],
    [11844.0 / 330415.0, -50337.0 / 660830.0, 316169.0 / 330415.0],
];
const D65_D50: [[f64; 3]; 3] = [
    [
        1.0479297925449969,
        0.022946870601609652,
        -0.05019226628920524,
    ],
    [
        0.02962780877005599,
        0.9904344267538799,
        -0.017073799063418826,
    ],
    [
        -0.009243040646204504,
        0.015055191490298152,
        0.7518742814281371,
    ],
];
const D50_D65: [[f64; 3]; 3] = [
    [0.955473421488075, -0.02309845494876471, 0.06325924320057072],
    [
        -0.0283697093338637,
        1.0099953980813041,
        0.021041441191917323,
    ],
    [
        0.012314014864481998,
        -0.020507649298898964,
        1.330365926242124,
    ],
];
const XYZ_LMS: [[f64; 3]; 3] = [
    [0.8190224379967030, 0.3619062600528904, -0.1288737815209879],
    [0.0329836539323885, 0.9292868615863434, 0.0361446663506424],
    [0.0481771893596242, 0.2642395317527308, 0.6335478284694309],
];
const LMS_OKLAB: [[f64; 3]; 3] = [
    [0.2104542683093140, 0.7936177747023054, -0.0040720430116193],
    [1.9779985324311684, -2.4285922420485799, 0.4505937096174110],
    [0.0259040424655478, 0.7827717124575296, -0.8086757549230774],
];
const LMS_XYZ: [[f64; 3]; 3] = [
    [1.2268798758459243, -0.5578149944602171, 0.2813910456659647],
    [-0.0405757452148008, 1.1122868032803170, -0.0717110580655164],
    [-0.0763729366746601, -0.4214933324022432, 1.5869240198367816],
];
const OKLAB_LMS: [[f64; 3]; 3] = [
    [1.0, 0.3963377773761749, 0.2158037573099136],
    [1.0, -0.1055613458156586, -0.0638541728258133],
    [1.0, -0.0894841775298119, -1.2914855480194092],
];

fn d50() -> [f64; 3] {
    [0.3457 / 0.3585, 1.0, (1.0 - 0.3457 - 0.3585) / 0.3585]
}

fn lab_xyz(lab: [f64; 3]) -> [f64; 3] {
    let k = 24389.0 / 27.0;
    let e = 216.0 / 24389.0;
    let f1 = (lab[0] + 16.0) / 116.0;
    let f0 = lab[1] / 500.0 + f1;
    let f2 = f1 - lab[2] / 200.0;
    let x = if f0.powi(3) > e {
        f0.powi(3)
    } else {
        (116.0 * f0 - 16.0) / k
    };
    let y = if lab[0] > k * e {
        f1.powi(3)
    } else {
        lab[0] / k
    };
    let z = if f2.powi(3) > e {
        f2.powi(3)
    } else {
        (116.0 * f2 - 16.0) / k
    };
    let w = d50();
    [x * w[0], y * w[1], z * w[2]]
}

fn xyz_lab(xyz: [f64; 3]) -> [f64; 3] {
    let k = 24389.0 / 27.0;
    let e = 216.0 / 24389.0;
    let w = d50();
    let f = [0, 1, 2].map(|i| {
        let v = xyz[i] / w[i];
        if v > e {
            v.cbrt()
        } else {
            (k * v + 16.0) / 116.0
        }
    });
    [
        116.0 * f[1] - 16.0,
        500.0 * (f[0] - f[1]),
        200.0 * (f[1] - f[2]),
    ]
}

fn hsl_rgb(h: f64, s: f64, l: f64) -> [f64; 3] {
    let (s, l) = (s / 100.0, l / 100.0);
    let f = |n: f64| {
        let k = (n + h / 30.0).rem_euclid(12.0);
        let a = s * l.min(1.0 - l);
        l - a * (k - 3.0).min(9.0 - k).min(1.0).max(-1.0)
    };
    [f(0.0), f(8.0), f(4.0)]
}

fn rgb_hsl(rgb: [f64; 3]) -> [f64; 3] {
    let max = rgb[0].max(rgb[1]).max(rgb[2]);
    let min = rgb[0].min(rgb[1]).min(rgb[2]);
    let l = (min + max) / 2.0;
    let d = max - min;
    let (mut h, mut s) = (f64::NAN, 0.0);
    if d != 0.0 {
        s = if l <= 1e-5 || (1.0 - l).abs() < 1e-5 {
            0.0
        } else {
            (max - l) / l.min(1.0 - l)
        };
        h = 60.0
            * if max == rgb[0] {
                (rgb[1] - rgb[2]) / d + if rgb[1] < rgb[2] { 6.0 } else { 0.0 }
            } else if max == rgb[1] {
                (rgb[2] - rgb[0]) / d + 2.0
            } else {
                (rgb[0] - rgb[1]) / d + 4.0
            };
    }
    if s < 0.0 {
        h += 180.0;
        s = -s;
    }
    if h >= 360.0 {
        h -= 360.0;
    }
    if s <= 1e-5 {
        h = f64::NAN;
        s = 0.0;
    }
    [h, s * 100.0, l * 100.0]
}

/// To XYZ (D65); a NaN hue counts as 0.
fn to_xyz(space: Space, c: [f64; 3]) -> [f64; 3] {
    let h = |v: f64| if v.is_nan() { 0.0 } else { v };
    match space {
        Space::Srgb => mul(SRGB_XYZ, c.map(lin_srgb)),
        Space::SrgbLinear => mul(SRGB_XYZ, c),
        Space::DisplayP3 => mul(P3_XYZ, c.map(lin_srgb)),
        Space::Oklab => mul(LMS_XYZ, mul(OKLAB_LMS, c).map(|v| v.powi(3))),
        Space::Oklch => {
            let r = h(c[2]).to_radians();
            to_xyz(Space::Oklab, [c[0], c[1] * r.cos(), c[1] * r.sin()])
        }
        Space::Lab => mul(D50_D65, lab_xyz(c)),
        Space::Lch => {
            let r = h(c[2]).to_radians();
            to_xyz(Space::Lab, [c[0], c[1] * r.cos(), c[1] * r.sin()])
        }
        Space::Hsl => to_xyz(Space::Srgb, hsl_rgb(h(c[0]), c[1], c[2])),
    }
}

fn polar(lab: [f64; 3], eps: f64) -> [f64; 3] {
    let c = lab[1].hypot(lab[2]);
    let mut h = lab[2].atan2(lab[1]).to_degrees();
    if h < 0.0 {
        h += 360.0;
    }
    if c <= eps {
        return [lab[0], 0.0, f64::NAN];
    }
    [lab[0], c, h]
}

fn from_xyz(space: Space, xyz: [f64; 3]) -> [f64; 3] {
    match space {
        Space::Srgb => mul(XYZ_SRGB, xyz).map(gam_srgb),
        Space::SrgbLinear => mul(XYZ_SRGB, xyz),
        Space::DisplayP3 => mul(XYZ_P3, xyz).map(gam_srgb),
        Space::Oklab => mul(LMS_OKLAB, mul(XYZ_LMS, xyz).map(f64::cbrt)),
        Space::Oklch => polar(from_xyz(Space::Oklab, xyz), 0.000004),
        Space::Lab => xyz_lab(mul(D65_D50, xyz)),
        Space::Lch => polar(from_xyz(Space::Lab, xyz), 0.0015),
        Space::Hsl => rgb_hsl(from_xyz(Space::Srgb, xyz)),
    }
}

fn hue_slot(space: Space) -> Option<usize> {
    match space {
        Space::Oklch | Space::Lch => Some(2),
        Space::Hsl => Some(0),
        _ => None,
    }
}

/// Analogous categories: R G B / L a b / L C H / H S L.
fn cats(space: Space) -> [u8; 3] {
    match space {
        Space::Srgb | Space::SrgbLinear | Space::DisplayP3 => [1, 2, 3],
        Space::Oklab | Space::Lab => [4, 7, 8],
        Space::Oklch | Space::Lch => [4, 5, 6],
        Space::Hsl => [6, 5, 4],
    }
}

/// A colour in `space`, with Color 4 §13.4 carry-forward and powerless
/// hues: `None` components are missing.
fn into_space(colour: &Colour, space: Space) -> ([Option<f64>; 3], Option<f64>) {
    let values = colour.c.map(|v| v.unwrap_or(0.0));
    if colour.space == space {
        return (colour.c, colour.alpha);
    }
    let converted = from_xyz(space, to_xyz(colour.space, values));
    let mut out = converted.map(|v| if v.is_nan() { None } else { Some(v) });
    let (from, to) = (cats(colour.space), cats(space));
    for j in 0..3 {
        if let Some(i) = from.iter().position(|c| *c == to[j])
            && colour.c[i].is_none()
        {
            out[j] = None;
        }
    }
    let rest_from: Vec<usize> = (0..3).filter(|&i| !to.contains(&from[i])).collect();
    let rest_to: Vec<usize> = (0..3).filter(|&j| !from.contains(&to[j])).collect();
    if !rest_from.is_empty() && rest_from.iter().all(|&i| colour.c[i].is_none()) {
        for j in rest_to {
            out[j] = None;
        }
    }
    (out, colour.alpha)
}

fn fixup_hue(a: f64, b: f64, hue: Hue) -> (f64, f64) {
    let (mut a, mut b) = (a.rem_euclid(360.0), b.rem_euclid(360.0));
    let d = b - a;
    match hue {
        Hue::Shorter => {
            if d > 180.0 {
                a += 360.0;
            } else if d < -180.0 {
                b += 360.0;
            }
        }
        Hue::Longer => {
            if d > 0.0 && d < 180.0 {
                a += 360.0;
            } else if d > -180.0 && d <= 0.0 {
                b += 360.0;
            }
        }
        Hue::Increasing => {
            if b < a {
                b += 360.0;
            }
        }
        Hue::Decreasing => {
            if a < b {
                a += 360.0;
            }
        }
    }
    (a, b)
}

/// Interpolates two colours of `space` at `w` (Color 4 §13: fill missing,
/// fix hues, premultiply, lerp, un-premultiply): unpremultiplied result
/// and alpha.
fn mix(a: &Colour, b: &Colour, w: f64, space: Space, hue: Hue) -> ([f64; 3], f64) {
    let (ca, aa) = into_space(a, space);
    let (cb, ab) = into_space(b, space);
    let mut x = [0.0; 3];
    let mut y = [0.0; 3];
    for i in 0..3 {
        let (p, q) = match (ca[i], cb[i]) {
            (Some(p), Some(q)) => (p, q),
            (Some(p), None) => (p, p),
            (None, Some(q)) => (q, q),
            (None, None) => (0.0, 0.0),
        };
        x[i] = p;
        y[i] = q;
    }
    let h = hue_slot(space);
    if let Some(h) = h {
        let (p, q) = fixup_hue(x[h], y[h], hue);
        x[h] = p;
        y[h] = q;
    }
    let (alpha_a, alpha_b) = match (aa, ab) {
        (Some(p), Some(q)) => (p, q),
        (Some(p), None) => (p, p),
        (None, Some(q)) => (q, q),
        (None, None) => (0.0, 0.0),
    };
    let alpha = alpha_a + (alpha_b - alpha_a) * w;
    let mut out = [0.0; 3];
    for i in 0..3 {
        if Some(i) == h {
            out[i] = x[i] + (y[i] - x[i]) * w;
        } else {
            let pre = x[i] * alpha_a + (y[i] * alpha_b - x[i] * alpha_a) * w;
            out[i] = if alpha > 0.0 { pre / alpha } else { 0.0 };
        }
    }
    (out, alpha)
}

// ---- gamut mapping (Color 4 §14.2.6 pseudocode, f64) ----------------------

fn srgb_oklab(rgb: [f64; 3]) -> [f64; 3] {
    from_xyz(Space::Oklab, mul(SRGB_XYZ, rgb))
}

fn oklab_srgb(lab: [f64; 3]) -> [f64; 3] {
    mul(XYZ_SRGB, to_xyz(Space::Oklab, lab))
}

fn ray(start: [f64; 3], end: [f64; 3]) -> Option<[f64; 3]> {
    let mut tfar = f64::INFINITY;
    let mut tnear = f64::NEG_INFINITY;
    let mut len = 0.0_f64;
    let mut mag = 0.0_f64;
    let mut dir = [0.0; 3];
    for i in 0..3 {
        let (a, b) = (start[i], end[i]);
        let d = b - a;
        dir[i] = d;
        len = len.max(d.abs());
        mag = mag.max(a.abs()).max(b.abs());
        if d != 0.0 {
            let t1 = -a / d;
            let t2 = (1.0 - a) / d;
            tnear = tnear.max(t1.min(t2));
            tfar = tfar.min(t1.max(t2));
        } else if !(0.0..=1.0).contains(&a) {
            return None;
        }
    }
    if len <= mag * 1e-12 || tnear > tfar || tfar < 0.0 {
        return None;
    }
    if tnear < 0.0 {
        tnear = tfar;
    }
    if !tnear.is_finite() {
        return None;
    }
    Some([0, 1, 2].map(|i| start[i] + dir[i] * tnear))
}

/// Ray Trace gamut mapping of linear sRGB to the sRGB cube.
#[must_use]
pub fn gamut_map(rgb: [f64; 3]) -> [f64; 3] {
    if rgb.iter().all(|v| (0.0..=1.0).contains(v)) {
        return rgb;
    }
    let lch = polar(srgb_oklab(rgb), 0.0);
    if lch[0] >= 1.0 {
        return [1.0; 3];
    }
    if lch[0] <= 0.0 {
        return [0.0; 3];
    }
    let (l0, h0) = (lch[0], lch[2].to_radians());
    let mut anchor = oklab_srgb([l0, 0.0, 0.0]).map(|v| v.clamp(0.0, 1.0));
    let (low, high) = (1e-12, 1.0 - 1e-12);
    let mut current = rgb;
    let mut last = rgb;
    for i in 0..4 {
        if i > 0 {
            let here = polar(srgb_oklab(current), 0.0);
            current = oklab_srgb([l0, here[1] * h0.cos(), here[1] * h0.sin()]);
        }
        let Some(hit) = ray(anchor, current) else {
            current = last;
            break;
        };
        if i > 0 && current.iter().all(|v| *v > low && *v < high) {
            anchor = current;
        }
        current = hit;
        last = hit;
    }
    current.map(|v| v.clamp(0.0, 1.0))
}

// ---- the gradient ----------------------------------------------------------

/// A gradient resolved for a box: the geometry, the stops (fixed up) and
/// the hints.
#[derive(Debug, Clone)]
pub struct Line {
    kind: Kind,
    stops: Vec<(Colour, f64)>,
    /// The hint in interval i, as a position.
    hints: Vec<Option<f64>>,
    space: Space,
    hue: Hue,
    repeating: bool,
    /// Output encoded (sRGB) or linear.
    encode: bool,
    empty: bool,
}

#[derive(Debug, Clone, Copy)]
enum Kind {
    Linear {
        cx: f64,
        cy: f64,
        sx: f64,
        sy: f64,
        length: f64,
    },
    Radial {
        cx: f64,
        cy: f64,
        ratio: f64,
    },
    ZeroWidth {
        cx: f64,
    },
    ZeroHeight,
    Conic {
        cx: f64,
        cy: f64,
        from: f64,
    },
}

/// Resolves `spec` for a `w × h` box.
#[must_use]
pub fn resolve(spec: &Spec, w: f64, h: f64, encode: bool) -> Line {
    let legacy = spec.items.iter().all(|i| match i {
        Item::Stop(c, _) => c.legacy,
        Item::Hint(_) => true,
    });
    let (space, hue) = spec.space.unwrap_or(if legacy {
        (Space::Srgb, Hue::Shorter)
    } else {
        (Space::Oklab, Hue::Shorter)
    });
    let at = |a: At, len: f64| a.0 + a.1 * len;
    let (kind, length) = match spec.shape {
        Shape::Linear(_) | Shape::LinearCorner { .. } if w <= 0.0 || h <= 0.0 => {
            (Kind::ZeroHeight, 0.0)
        }
        Shape::Linear(angle) => {
            let a = angle.to_radians();
            let length = (w * a.sin()).abs() + (h * a.cos()).abs();
            (
                Kind::Linear {
                    cx: w / 2.0,
                    cy: h / 2.0,
                    sx: a.sin(),
                    sy: -a.cos(),
                    length,
                },
                length,
            )
        }
        Shape::LinearCorner { right, top } => {
            // Perpendicular to the diagonal between the neighbouring corners.
            let mut dx = if right { h } else { -h };
            let mut dy = if top { -w } else { w };
            let n = dx.hypot(dy);
            dx /= n;
            dy /= n;
            let length = (w * dx).abs() + (h * dy).abs();
            (
                Kind::Linear {
                    cx: w / 2.0,
                    cy: h / 2.0,
                    sx: dx,
                    sy: dy,
                    length,
                },
                length,
            )
        }
        Shape::Radial { circle, size, x, y } => {
            let (cx, cy) = (at(x, w), at(y, h));
            let (sxc, sxf) = (cx.abs().min((w - cx).abs()), cx.abs().max((w - cx).abs()));
            let (syc, syf) = (cy.abs().min((h - cy).abs()), cy.abs().max((h - cy).abs()));
            let (rx, ry) = match (circle, size) {
                (true, Size::ClosestSide) => (sxc.min(syc), sxc.min(syc)),
                (true, Size::FarthestSide) => (sxf.max(syf), sxf.max(syf)),
                (true, Size::ClosestCorner) => (sxc.hypot(syc), sxc.hypot(syc)),
                (true, Size::FarthestCorner) => (sxf.hypot(syf), sxf.hypot(syf)),
                (false, Size::ClosestSide) => (sxc, syc),
                (false, Size::FarthestSide) => (sxf, syf),
                // The ellipse through the corner with the side aspect:
                // hypot(dx/sx, dy/sy) with dx = sx, dy = sy is √2. A zero
                // side stays zero (the design note's reading, D9's table).
                (false, Size::ClosestCorner) => (sxc * 2.0_f64.sqrt(), syc * 2.0_f64.sqrt()),
                (false, Size::FarthestCorner) => (sxf * 2.0_f64.sqrt(), syf * 2.0_f64.sqrt()),
                (_, Size::Explicit(rx, ry)) => (rx, ry),
            };
            if circle {
                (Kind::Radial { cx, cy, ratio: 1.0 }, rx)
            } else if rx == 0.0 {
                (Kind::ZeroWidth { cx }, 0.0)
            } else if ry == 0.0 {
                (Kind::ZeroHeight, rx)
            } else {
                (
                    Kind::Radial {
                        cx,
                        cy,
                        ratio: rx / ry,
                    },
                    rx,
                )
            }
        }
        Shape::Conic { from, x, y } => (
            Kind::Conic {
                cx: at(x, w),
                cy: at(y, h),
                from: from.rem_euclid(360.0),
            },
            360.0,
        ),
    };
    // Fix-up, Images 4 §3.5.3.
    let mut list: Vec<(Option<Colour>, Option<f64>)> = Vec::new();
    for item in &spec.items {
        match item {
            Item::Stop(c, p) => list.push((Some(*c), p.map(|p| at(p, length)))),
            Item::Hint(p) => list.push((None, Some(at(*p, length)))),
        }
    }
    let first = list.iter().position(|e| e.0.is_some()).unwrap();
    let last = list.iter().rposition(|e| e.0.is_some()).unwrap();
    if list[first].1.is_none() {
        list[first].1 = Some(0.0);
    }
    if list[last].1.is_none() {
        list[last].1 = Some(length);
    }
    let mut max = f64::NEG_INFINITY;
    for e in &mut list {
        if let Some(p) = &mut e.1 {
            if *p < max {
                *p = max;
            }
            max = max.max(*p);
        }
    }
    let stop_idx: Vec<usize> = (0..list.len()).filter(|&i| list[i].0.is_some()).collect();
    let mut k = 0;
    while k < stop_idx.len() {
        if list[stop_idx[k]].1.is_some() {
            k += 1;
            continue;
        }
        let s = k;
        while list[stop_idx[k]].1.is_none() {
            k += 1;
        }
        let (a, b) = (
            list[stop_idx[s - 1]].1.unwrap(),
            list[stop_idx[k]].1.unwrap(),
        );
        let n = (k - s + 1) as f64;
        for (j, &i) in stop_idx[s..k].iter().enumerate() {
            list[i].1 = Some(a + (b - a) * (j + 1) as f64 / n);
        }
    }
    let mut stops = Vec::new();
    let mut hints = Vec::new();
    let mut pending = None;
    for (c, p) in list {
        match c {
            Some(c) => {
                if !stops.is_empty() {
                    hints.push(pending.take());
                }
                stops.push((c, p.unwrap()));
            }
            None => pending = p,
        }
    }
    Line {
        kind,
        stops,
        hints,
        space,
        hue,
        repeating: spec.repeating,
        encode,
        empty: w <= 0.0 || h <= 0.0,
    }
}

impl Line {
    /// The mean colour over `[t0, t1]` by a composite midpoint sum of `n`
    /// steps in `f64`: no assumption about where the colour is steep (a
    /// hint near 0 or 1), at the cost of `n` evaluations.
    #[must_use]
    pub fn average_fine(&self, t0: f64, t1: f64, n: usize) -> [f64; 4] {
        let mut sum = [0.0; 4];
        let step = (t1 - t0) / n as f64;
        for i in 0..n {
            let v = self.at(t0 + (i as f64 + 0.5) * step);
            for c in 0..4 {
                sum[c] += v[c];
            }
        }
        sum.map(|c| c / n as f64)
    }

    /// The colour of the line at `t`, premultiplied, stored encoding.
    fn at(&self, t: f64) -> [f64; 4] {
        let n = self.stops.len();
        let finish = |(c, a): ([f64; 3], f64)| -> [f64; 4] {
            let a = a.clamp(0.0, 1.0);
            if a <= 0.0 {
                return [0.0; 4];
            }
            let lin = gamut_map(mul(XYZ_SRGB, to_xyz(self.space, c)));
            let out = if self.encode { lin.map(gam_srgb) } else { lin };
            [out[0] * a, out[1] * a, out[2] * a, a]
        };
        let own = |i: usize| {
            let c = &self.stops[i].0;
            finish(mix(c, c, 0.0, self.space, self.hue))
        };
        let mut t = t;
        if self.repeating && n > 1 {
            let (first, last) = (self.stops[0].1, self.stops[n - 1].1);
            let period = last - first;
            if period > 1e-9 {
                t = first + (t - first).rem_euclid(period);
            }
        }
        if t < self.stops[0].1 {
            return own(0);
        }
        if t >= self.stops[n - 1].1 {
            return own(n - 1);
        }
        // The last stop at or before t.
        let i = (0..n).rposition(|i| self.stops[i].1 <= t).unwrap();
        let (a, b) = (&self.stops[i], &self.stops[i + 1]);
        let len = b.1 - a.1;
        let p = if len > 0.0 { (t - a.1) / len } else { 0.0 };
        let c = match self.hints[i] {
            Some(h) if len > 0.0 => {
                let hh = (h - a.1) / len;
                if hh <= 0.0 {
                    if p > 0.0 { 1.0 } else { 0.0 }
                } else if hh >= 1.0 {
                    if p < 1.0 { 0.0 } else { 1.0 }
                } else {
                    p.powf(0.5_f64.ln() / hh.ln())
                }
            }
            _ => p,
        };
        finish(mix(&a.0, &b.0, c, self.space, self.hue))
    }

    /// The period's true average (the line's integral over one period / its
    /// length), by adaptive Simpson on `at`.
    fn average(&self) -> [f64; 4] {
        let n = self.stops.len();
        let (a, b) = (self.stops[0].1, self.stops[n - 1].1);
        if b - a <= 1e-9 {
            // Images 3 §3.3: evenly spaced, an arbitrary distance apart.
            let mut spaced = self.clone();
            for (i, s) in spaced.stops.iter_mut().enumerate() {
                s.1 = i as f64;
            }
            spaced.hints = vec![None; n.saturating_sub(1)];
            spaced.repeating = false;
            if n == 1 {
                return spaced.at(0.0);
            }
            return spaced
                .integral(0.0, (n - 1) as f64)
                .map(|v| v / (n - 1) as f64);
        }
        let mut plain = self.clone();
        plain.repeating = false;
        plain.integral(a, b).map(|v| v / (b - a))
    }

    fn integral(&self, a: f64, b: f64) -> [f64; 4] {
        // Split at stops so each piece is smooth.
        let mut cuts = vec![a];
        for s in &self.stops {
            if s.1 > a && s.1 < b {
                cuts.push(s.1);
            }
        }
        cuts.push(b);
        let mut out = [0.0; 4];
        for w in cuts.windows(2) {
            let n = 400;
            let h = (w[1] - w[0]) / f64::from(n);
            for k in 0..n {
                // Gauss–Legendre 4 on each of n sub-intervals.
                let (x0, x1) = (w[0] + h * f64::from(k), w[0] + h * f64::from(k + 1));
                let (m, r) = ((x0 + x1) / 2.0, (x1 - x0) / 2.0);
                for (x, wt) in [
                    (-0.861_136_311_594_052_6, 0.347_854_845_137_453_9),
                    (-0.339_981_043_584_856_3, 0.652_145_154_862_546_1),
                    (0.339_981_043_584_856_3, 0.652_145_154_862_546_1),
                    (0.861_136_311_594_052_6, 0.347_854_845_137_453_9),
                ] {
                    let c = self.at(m + r * x);
                    for i in 0..4 {
                        out[i] += wt * r * c[i];
                    }
                }
            }
        }
        out
    }

    /// The colour at a point of the box.
    #[must_use]
    pub fn point(&self, x: f64, y: f64) -> [f64; 4] {
        if self.empty {
            return [0.0; 4];
        }
        let t = match self.kind {
            Kind::Linear {
                cx,
                cy,
                sx,
                sy,
                length,
            } => (x - cx) * sx + (y - cy) * sy + length / 2.0,
            Kind::Radial { cx, cy, ratio } => (x - cx).hypot((y - cy) * ratio),
            Kind::ZeroWidth { cx } => (x - cx).abs(),
            Kind::ZeroHeight => {
                return if self.repeating {
                    self.average()
                } else {
                    self.at(f64::INFINITY)
                };
            }
            Kind::Conic { cx, cy, from } => {
                ((x - cx).atan2(cy - y).to_degrees() - from).rem_euclid(360.0)
            }
        };
        if self.repeating {
            let n = self.stops.len();
            if n < 2 || self.stops[n - 1].1 - self.stops[0].1 <= 1e-9 {
                return self.average();
            }
        }
        self.at(t)
    }

    /// The period average (exposed for minification tests).
    #[must_use]
    pub fn period_average(&self) -> [f64; 4] {
        self.average()
    }
}

/// The painted shape, in device pixels: `[l, t, r, b]`, corner radii, and
/// the gradient box's origin and scale (device px per box px).
#[derive(Debug, Clone, Copy)]
pub struct Placement {
    pub rect: [f64; 4],
    pub radii: [[f64; 2]; 4],
    pub origin: [f64; 2],
    pub scale: f64,
    pub opacity: f64,
}

fn inside(p: &Placement, x: f64, y: f64) -> bool {
    let [l, t, r, b] = p.rect;
    if x < l || x > r || y < t || y > b {
        return false;
    }
    for (i, [rx, ry]) in p.radii.iter().enumerate() {
        if *rx <= 0.0 || *ry <= 0.0 {
            continue;
        }
        let cx = if i == 0 || i == 3 { l + rx } else { r - rx };
        let cy = if i < 2 { t + ry } else { b - ry };
        let outside_x = if i == 0 || i == 3 { x < cx } else { x > cx };
        let outside_y = if i < 2 { y < cy } else { y > cy };
        if outside_x && outside_y && ((x - cx) / rx).powi(2) + ((y - cy) / ry).powi(2) > 1.0 {
            return false;
        }
    }
    true
}

/// The box-filtered value of device pixel `(px, py)`: the point colour ×
/// the shape's indicator × opacity, integrated over the pixel square by
/// adaptive cubature to `tolerance`.
#[must_use]
pub fn pixel(line: &Line, place: &Placement, px: i64, py: i64, tolerance: f64) -> [f64; 4] {
    let f = |x: f64, y: f64| -> [f64; 4] {
        if !inside(place, x, y) {
            return [0.0; 4];
        }
        let c = line.point(
            (x - place.origin[0]) / place.scale,
            (y - place.origin[1]) / place.scale,
        );
        c.map(|v| v * place.opacity)
    };
    let (x0, y0) = (px as f64, py as f64);
    cell(&f, x0, y0, 1.0, tolerance, 0)
}

/// For a horizontal linear gradient (`t` = x in box units) whose period
/// is far below a pixel: the colour integrated exactly along `t` over the
/// pixel's span (1D, split at every stop of every period), times the
/// pixel's covered area. Refining the colour by cubature instead would
/// split every cell to the deepest level.
#[must_use]
pub fn minified_pixel(
    line: &Line,
    place: &Placement,
    px: i64,
    py: i64,
    tolerance: f64,
) -> [f64; 4] {
    let f = |x: f64, y: f64| -> [f64; 4] {
        if inside(place, x, y) {
            [1.0; 4]
        } else {
            [0.0; 4]
        }
    };
    let area = cell(&f, px as f64, py as f64, 1.0, tolerance, 0)[0];
    let span = |x0: f64, x1: f64| -> [f64; 4] {
        let t0 = (x0 - place.origin[0]) / place.scale;
        let t1 = (x1 - place.origin[0]) / place.scale;
        line.average_between(t0, t1)
    };
    let (x, y) = (px as f64, py as f64);
    if area >= 1.0 - 1e-12 {
        return span(x, x + 1.0).map(|v| v * place.opacity);
    }
    // Covered in part (a corner): 64 columns, each its exact 1D colour
    // times its own covered share (64 rows of point tests).
    let mut out = [0.0; 4];
    let n = 64;
    for i in 0..n {
        let (c0, c1) = (x + i as f64 / n as f64, x + (i + 1) as f64 / n as f64);
        let mut covered = 0usize;
        for j in 0..n {
            if inside(place, (c0 + c1) / 2.0, y + (j as f64 + 0.5) / n as f64) {
                covered += 1;
            }
        }
        if covered == 0 {
            continue;
        }
        let share = covered as f64 / (n * n) as f64;
        let c = span(c0, c1);
        for k in 0..4 {
            out[k] += c[k] * share * place.opacity;
        }
    }
    out
}

impl Line {
    /// The exact mean colour over `[t0, t1]` of the line (repeating
    /// included): 5-point Gauss–Legendre between consecutive stops of every
    /// period.
    #[must_use]
    pub fn average_between(&self, t0: f64, t1: f64) -> [f64; 4] {
        let mut sum = [0.0; 4];
        let n = self.stops.len();
        let (first, last) = (self.stops[0].1, self.stops[n - 1].1);
        let period = last - first;
        let mut cuts = vec![t0, t1];
        if self.repeating && period > 1e-9 {
            let k0 = ((t0 - first) / period).floor() as i64;
            let k1 = ((t1 - first) / period).ceil() as i64;
            for k in k0..=k1 {
                for s in &self.stops {
                    let u = s.1 + k as f64 * period;
                    if u > t0 && u < t1 {
                        cuts.push(u);
                    }
                }
            }
        } else {
            for s in &self.stops {
                if s.1 > t0 && s.1 < t1 {
                    cuts.push(s.1);
                }
            }
        }
        cuts.sort_by(f64::total_cmp);
        for w in cuts.windows(2) {
            let (a, b) = (w[0], w[1]);
            let (m, r) = ((a + b) / 2.0, (b - a) / 2.0);
            for (x, wt) in [
                (-0.906_179_845_938_664, 0.236_926_885_056_189_1),
                (-0.538_469_310_105_683_1, 0.478_628_670_499_366_5),
                (0.0, 0.568_888_888_888_888_9),
                (0.538_469_310_105_683_1, 0.478_628_670_499_366_5),
                (0.906_179_845_938_664, 0.236_926_885_056_189_1),
            ] {
                let c = self.at(m + r * x);
                for i in 0..4 {
                    sum[i] += wt * r * c[i];
                }
            }
        }
        sum.map(|v| v / (t1 - t0))
    }
}

fn cell(
    f: &impl Fn(f64, f64) -> [f64; 4],
    x: f64,
    y: f64,
    s: f64,
    tol: f64,
    depth: u32,
) -> [f64; 4] {
    // Always refined to 1/8 px cells; then a cell is refined further while
    // its 4×4 samples jump (a hard edge, a stop, the shape's boundary
    // crosses it) or its 2×2 and 4×4 estimates disagree, down to 1/1024 px.
    const MIN_DEPTH: u32 = 3;
    const MAX_DEPTH: u32 = 10;
    let refine = |out: &mut [f64; 4]| {
        let h = s / 2.0;
        for (dx, dy) in [(0.0, 0.0), (h, 0.0), (0.0, h), (h, h)] {
            let c = cell(f, x + dx, y + dy, h, tol, depth + 1);
            for i in 0..4 {
                out[i] += c[i] / 4.0;
            }
        }
    };
    let mut out = [0.0; 4];
    if depth < MIN_DEPTH {
        refine(&mut out);
        return out;
    }
    let mut samples = [[0.0; 4]; 16];
    for j in 0..4 {
        for i in 0..4 {
            samples[j * 4 + i] = f(
                x + (i as f64 + 0.5) * s / 4.0,
                y + (j as f64 + 0.5) * s / 4.0,
            );
        }
    }
    let mut fine = [0.0; 4];
    let mut low = [f64::INFINITY; 4];
    let mut high = [f64::NEG_INFINITY; 4];
    for sample in &samples {
        for c in 0..4 {
            fine[c] += sample[c] / 16.0;
            low[c] = low[c].min(sample[c]);
            high[c] = high[c].max(sample[c]);
        }
    }
    let coarse = f(x + s / 2.0, y + s / 2.0);
    let jump = (0..4).map(|c| high[c] - low[c]).fold(0.0, f64::max);
    let error = (0..4)
        .map(|c| (coarse[c] - fine[c]).abs())
        .fold(0.0, f64::max);
    if depth >= MAX_DEPTH || (jump <= 0.02 && error <= tol) {
        return fine;
    }
    refine(&mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn red_is_oklch_0_628_0_2577_29_234() {
        let lch = from_xyz(Space::Oklch, to_xyz(Space::Srgb, [1.0, 0.0, 0.0]));
        assert!(
            (lch[0] - 0.628).abs() < 5e-4
                && (lch[1] - 0.2577).abs() < 5e-5
                && (lch[2] - 29.234).abs() < 5e-4
        );
    }

    #[test]
    fn gamut_mapping_is_a_no_op_in_gamut() {
        assert_eq!(gamut_map([0.2, 0.4, 0.6]), [0.2, 0.4, 0.6]);
    }
}
