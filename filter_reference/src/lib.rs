//! An independent `f64` reference for CSS filter effects, used by
//! luminate's tests to measure the production code
//! (`iced_animate::filter`, its `f32` CPU path and its GPU shader) against
//! something that shares none of its code.
//!
//! Written from the texts directly, step by step, as the spec chains its
//! primitives (Filter Effects 1 §9.1, §9.6, §9.7, §9.12, §13.1) and
//! deliberately unlike the production code:
//!
//! - every function is its own step — unpremultiply, apply, clamp,
//!   premultiply — with no fusion and no dropping of identities;
//! - the colour matrices are typed from §13.1 and §9.6 as written (the
//!   hue rotation as the sum of its three matrices), the transfer functions
//!   from §9.7's table and linear formulas;
//! - the Gaussian's weights are the integral of the Gaussian against the
//!   input texel's box and the output texel's box, integrated piece by
//!   piece from the definition (not the production code's second
//!   difference), with tails from a continued fraction, out to `1e-16`
//!   of mass: no truncation that matters;
//! - a drop shadow is §13.1.10's chain literally: the alpha blurred, then
//!   offset as its own resampling, flooded, `in`, merged.
//!
//! The pixel model (the plan's F6 reading): a texel is a constant square;
//! a blur convolves that picture with the Gaussian and gives each output
//! texel the average over its own square. A fractional offset is the same
//! model with no blur: linear interpolation.

#![allow(
    missing_docs,
    clippy::many_single_char_names,
    clippy::unreadable_literal,
    clippy::excessive_precision,
    clippy::needless_range_loop,
    clippy::missing_panics_doc,
    clippy::must_use_candidate,
    clippy::cast_possible_wrap,
    clippy::cast_lossless,
    clippy::manual_clamp
)]

use std::f64::consts::PI;

pub mod disc;
pub mod geometry;

// ---- the error function ---------------------------------------------

/// `erfc(x)`: Taylor's series of `erf` near zero, the classical continued
/// fraction (evaluated backwards) beyond.
pub fn erfc(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x < 0.0 {
        return 2.0 - erfc(-x);
    }
    if x == 0.0 {
        return 1.0;
    }
    if x < 1.5 {
        // erf(x) = 2/√π Σ (−1)ⁿ x^(2n+1) / (n! (2n+1)); for 0 < x < 1.5 the
        // terms fall below 1e-18 of the sum within 60 terms.
        let mut sum = 0.0;
        let mut power = x; // x^(2n+1) (−1)ⁿ / n!
        for n in 0..100 {
            let n = f64::from(n);
            let term = power / (2.0 * n + 1.0);
            sum += term;
            if term.abs() <= 1e-18 * sum.abs() {
                break;
            }
            power *= -x * x / (n + 1.0);
        }
        return 1.0 - 2.0 / PI.sqrt() * sum;
    }
    // erfc(x) = e^(−x²)/√π · 1/(x + (1/2)/(x + 1/(x + (3/2)/(x + 2/(x + …))))),
    // by the modified Lentz method until a term changes nothing.
    let tiny = 1e-300;
    let mut f = x;
    let mut c = x;
    let mut d = 0.0;
    for k in 1..=2000 {
        let a = f64::from(k) / 2.0;
        d = x + a * d;
        if d.abs() < tiny {
            d = tiny;
        }
        c = x + a / c;
        if c.abs() < tiny {
            c = tiny;
        }
        d = 1.0 / d;
        let delta = c * d;
        f *= delta;
        if (delta - 1.0).abs() < 1e-17 {
            break;
        }
    }
    (-x * x).exp() / PI.sqrt() / f
}

/// The standard normal distribution function.
pub fn phi_cdf(z: f64) -> f64 {
    0.5 * erfc(-z / std::f64::consts::SQRT_2)
}

/// The standard normal upper tail, `1 − Φ(z)`, accurate in the tail.
pub fn upper_tail(z: f64) -> f64 {
    0.5 * erfc(z / std::f64::consts::SQRT_2)
}

/// `Φ(b) − Φ(a)` for `a ≤ b`, accurate in both tails.
pub fn normal_mass(a: f64, b: f64) -> f64 {
    if a >= 0.0 {
        upper_tail(a) - upper_tail(b)
    } else if b <= 0.0 {
        upper_tail(-b) - upper_tail(-a)
    } else {
        1.0 - upper_tail(-a) - upper_tail(b)
    }
}

fn gaussian(sigma: f64, v: f64) -> f64 {
    (-(v * v) / (2.0 * sigma * sigma)).exp() / (sigma * (2.0 * PI).sqrt())
}

/// The weight an input texel gives an output texel when the input's
/// centre sits `t` texels from the point the output reads: the Gaussian of
/// standard deviation `sigma` integrated against both texels' squares,
/// i.e. `∫ tent(u) G(t − u) du` with `tent(u) = max(0, 1 − |u|)`.
///
/// Integrated piece by piece: on each half of the tent, `∫ (a + b·u)
/// G(t − u) du` in closed form from `Φ` and `G`. With `sigma == 0` it is
/// the tent itself: linear interpolation.
pub fn kernel_weight(sigma: f64, t: f64) -> f64 {
    if sigma == 0.0 {
        return (1.0 - t.abs()).max(0.0);
    }
    if sigma >= 50.0 {
        // The closed form's two terms grow like |t|·mass and cancel; here
        // the integrand is smooth over the tent, so a composite Simpson
        // rule (400 intervals per half) holds relative accuracy.
        let simpson = |sign: f64| {
            let n = 400;
            let h = 1.0 / f64::from(n);
            let f = |k: i32| {
                let u = sign * f64::from(k) * h;
                (1.0 - u.abs()) * gaussian(sigma, t - u)
            };
            let mut sum = f(0) + f(n);
            for k in 1..n {
                sum += f(k) * if k % 2 == 1 { 4.0 } else { 2.0 };
            }
            sum * h / 3.0
        };
        return simpson(1.0) + simpson(-1.0);
    }
    // ∫_{u0}^{u1} (a + b u) G(t − u) du, substituting v = t − u:
    // = ∫_{t−u1}^{t−u0} (a + b (t − v)) G(v) dv
    // = (a + b t)(Φ((t−u0)/σ) − Φ((t−u1)/σ)) − b σ² (G(t−u1) − G(t−u0)).
    let piece = |a: f64, b: f64, u0: f64, u1: f64| {
        let (v0, v1) = (t - u1, t - u0);
        let mass = normal_mass(v0 / sigma, v1 / sigma);
        (a + b * t) * mass - b * sigma * sigma * (gaussian(sigma, v0) - gaussian(sigma, v1))
    };
    // tent = 1 + u on [−1, 0], 1 − u on [0, 1].
    piece(1.0, 1.0, -1.0, 0.0) + piece(1.0, -1.0, 0.0, 1.0)
}

// ---- the functions --------------------------------------------------

/// A filter function, its arguments as authored (CSS's used values are
/// applied here: amounts over 1 clamp where the text says so).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Function {
    /// Standard deviation in texels.
    Blur(f64),
    Brightness(f64),
    Contrast(f64),
    Grayscale(f64),
    /// Degrees.
    HueRotate(f64),
    Invert(f64),
    Opacity(f64),
    Saturate(f64),
    Sepia(f64),
    /// Offset and standard deviation in texels; the colour plain (not
    /// premultiplied) sRGB and alpha.
    DropShadow {
        dx: f64,
        dy: f64,
        std_dev: f64,
        color: [f64; 4],
    },
}

/// A premultiplied RGBA pixel.
pub type Pixel = [f64; 4];

fn unpremultiply(p: Pixel) -> Pixel {
    if p[3] <= 0.0 {
        [0.0, 0.0, 0.0, 0.0]
    } else {
        [p[0] / p[3], p[1] / p[3], p[2] / p[3], p[3]]
    }
}

fn premultiply(c: Pixel) -> Pixel {
    [c[0] * c[3], c[1] * c[3], c[2] * c[3], c[3]]
}

fn clamp01(v: f64) -> f64 {
    v.max(0.0).min(1.0)
}

/// §9.6 `feColorMatrix type="matrix"`: 20 values, row-major, on
/// unpremultiplied (R, G, B, A, 1).
fn color_matrix(values: [f64; 20], c: Pixel) -> Pixel {
    let mut out = [0.0; 4];
    for row in 0..4 {
        let m = &values[row * 5..row * 5 + 5];
        out[row] = m[0] * c[0] + m[1] * c[1] + m[2] * c[2] + m[3] * c[3] + m[4];
    }
    out
}

/// §9.7 `type="table"`.
fn table(values: &[f64], c: f64) -> f64 {
    let n = values.len() - 1;
    if c >= 1.0 {
        return values[n];
    }
    let k = ((c * n as f64).floor() as usize).min(n - 1);
    values[k] + (c - k as f64 / n as f64) * n as f64 * (values[k + 1] - values[k])
}

/// §9.7 `type="linear"`.
fn linear(slope: f64, intercept: f64, c: f64) -> f64 {
    slope * c + intercept
}

fn grayscale_values(amount: f64) -> [f64; 20] {
    let k = 1.0 - amount.min(1.0);
    [
        0.2126 + 0.7874 * k,
        0.7152 - 0.7152 * k,
        0.0722 - 0.0722 * k,
        0.0,
        0.0,
        0.2126 - 0.2126 * k,
        0.7152 + 0.2848 * k,
        0.0722 - 0.0722 * k,
        0.0,
        0.0,
        0.2126 - 0.2126 * k,
        0.7152 - 0.7152 * k,
        0.0722 + 0.9278 * k,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
    ]
}

fn sepia_values(amount: f64) -> [f64; 20] {
    let k = 1.0 - amount.min(1.0);
    [
        0.393 + 0.607 * k,
        0.769 - 0.769 * k,
        0.189 - 0.189 * k,
        0.0,
        0.0,
        0.349 - 0.349 * k,
        0.686 + 0.314 * k,
        0.168 - 0.168 * k,
        0.0,
        0.0,
        0.272 - 0.272 * k,
        0.534 - 0.534 * k,
        0.131 + 0.869 * k,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
    ]
}

fn saturate_values(s: f64) -> [f64; 20] {
    [
        0.213 + 0.787 * s,
        0.715 - 0.715 * s,
        0.072 - 0.072 * s,
        0.0,
        0.0,
        0.213 - 0.213 * s,
        0.715 + 0.285 * s,
        0.072 - 0.072 * s,
        0.0,
        0.0,
        0.213 - 0.213 * s,
        0.715 - 0.715 * s,
        0.072 + 0.928 * s,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
    ]
}

/// §9.6 `type="hueRotate"`: the sum of its three 3×3 matrices.
fn hue_rotate_values(degrees: f64) -> [f64; 20] {
    let base = [
        [0.213, 0.715, 0.072],
        [0.213, 0.715, 0.072],
        [0.213, 0.715, 0.072],
    ];
    let cosine = [
        [0.787, -0.715, -0.072],
        [-0.213, 0.285, -0.072],
        [-0.213, -0.715, 0.928],
    ];
    let sine = [
        [-0.213, -0.715, 0.928],
        [0.143, 0.140, -0.283],
        [-0.787, 0.715, 0.072],
    ];
    let radians = (degrees % 360.0) * PI / 180.0;
    let (sin, cos) = radians.sin_cos();
    let mut values = [0.0; 20];
    for row in 0..3 {
        for col in 0..3 {
            values[row * 5 + col] = base[row][col] + cos * cosine[row][col] + sin * sine[row][col];
        }
    }
    values[18] = 1.0;
    values
}

/// One pointwise function on a premultiplied pixel, as its own primitive:
/// unpremultiplied, applied, clamped, premultiplied. `None` for blur and
/// drop-shadow, which are not pointwise.
pub fn pointwise(function: &Function, p: Pixel) -> Option<Pixel> {
    let c = unpremultiply(p);
    let out = match *function {
        Function::Grayscale(a) => color_matrix(grayscale_values(a), c),
        Function::Sepia(a) => color_matrix(sepia_values(a), c),
        Function::Saturate(s) => color_matrix(saturate_values(s), c),
        Function::HueRotate(d) => color_matrix(hue_rotate_values(d), c),
        Function::Invert(a) => {
            let a = a.min(1.0);
            let f = |v| table(&[a, 1.0 - a], v);
            [f(c[0]), f(c[1]), f(c[2]), c[3]]
        }
        Function::Opacity(a) => {
            let a = a.min(1.0);
            [c[0], c[1], c[2], table(&[0.0, a], c[3])]
        }
        Function::Brightness(a) => {
            let f = |v| linear(a, 0.0, v);
            [f(c[0]), f(c[1]), f(c[2]), c[3]]
        }
        Function::Contrast(a) => {
            let f = |v| linear(a, -(0.5 * a) + 0.5, v);
            [f(c[0]), f(c[1]), f(c[2]), c[3]]
        }
        Function::Blur(_) | Function::DropShadow { .. } => return None,
    };
    Some(premultiply(out.map(clamp01)))
}

/// A chain of pointwise functions on one pixel, step by step.
pub fn pointwise_chain(functions: &[Function], mut p: Pixel) -> Pixel {
    for function in functions {
        p = pointwise(function, p).expect("a pointwise function");
    }
    p
}

// ---- images ---------------------------------------------------------

/// A premultiplied image; everything outside it is transparent black (the
/// `filter` property's `edgeMode="none"`). Callers pad it so that what a
/// filter draws outside the content fits.
#[derive(Debug, Clone, PartialEq)]
pub struct Image {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<Pixel>,
}

impl Image {
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            pixels: vec![[0.0; 4]; width * height],
        }
    }

    pub fn at(&self, x: i64, y: i64) -> Pixel {
        if x < 0 || y < 0 || x >= self.width as i64 || y >= self.height as i64 {
            return [0.0; 4];
        }
        self.pixels[y as usize * self.width + x as usize]
    }

    pub fn set(&mut self, x: usize, y: usize, p: Pixel) {
        self.pixels[y * self.width + x] = p;
    }
}

/// The weights of one axis: output texel `x` reads input `x + i` for each
/// `(i, w)`; the kernel's centre sits at `shift` texels (the input moves by
/// `shift`).
pub fn axis_weights(sigma: f64, shift: f64) -> Vec<(i64, f64)> {
    // Beyond 8.6σ + 1 the Gaussian's mass is below 1e-17.
    let reach = 8.6 * sigma + 1.0;
    let first = (-shift - reach).floor() as i64;
    let last = (-shift + reach).ceil() as i64;
    (first..=last)
        .map(|i| (i, kernel_weight(sigma, i as f64 + shift)))
        .filter(|(_, w)| *w != 0.0)
        .collect()
}

/// Along one axis, what output texel `x` takes from content of value 1 on
/// texels `lo..hi` (0 elsewhere) under §13.1.10's literal chain: the blur,
/// then the offset `shift` by the texel model. Summed over the block, at any
/// σ: for the extreme blurs no image could hold.
pub fn block_axis(sigma: f64, shift: f64, lo: i64, hi: i64, x: i64) -> f64 {
    let n = shift.floor();
    let mu = shift - n;
    (lo..hi)
        .map(|s| {
            let t = (s - x) as f64 + n;
            (1.0 - mu) * kernel_weight(sigma, t) + mu * kernel_weight(sigma, t + 1.0)
        })
        .sum()
}

fn convolve(image: &Image, sigma: f64, shift: (f64, f64), alpha_only: bool) -> Image {
    let wx = axis_weights(sigma, shift.0);
    let wy = axis_weights(sigma, shift.1);
    let mut rows = Image::new(image.width, image.height);
    for y in 0..image.height {
        for x in 0..image.width {
            let mut sum = [0.0; 4];
            for &(i, w) in &wx {
                let p = image.at(x as i64 + i, y as i64);
                for c in 0..4 {
                    sum[c] += w * p[c];
                }
            }
            rows.set(x, y, sum);
        }
    }
    let mut out = Image::new(image.width, image.height);
    for y in 0..image.height {
        for x in 0..image.width {
            let mut sum = [0.0; 4];
            for &(j, w) in &wy {
                let p = rows.at(x as i64, y as i64 + j);
                for c in 0..4 {
                    sum[c] += w * p[c];
                }
            }
            if alpha_only {
                sum = [0.0, 0.0, 0.0, sum[3]];
            }
            out.set(x, y, sum.map(clamp01));
        }
    }
    out
}

/// `feGaussianBlur` with `edgeMode="mirror"` (Filter Effects 1 §9.14: "the
/// input image is extended by taking color values mirrored across the edge
/// being sampled beyond", its example repeating the edge texel) at the box
/// `x0..x1`, `y0..y1`, as a backdrop filter runs it (Filter Effects 2
/// §2.1): output within the box.
pub fn blur_mirrored(image: &Image, sigma: f64, b: (usize, usize, usize, usize)) -> Image {
    let reflect = |i: i64, lo: i64, hi: i64| {
        let n = hi - lo;
        let mut m = (i - lo) % (2 * n);
        if m < 0 {
            m += 2 * n;
        }
        if m < n { lo + m } else { lo + 2 * n - 1 - m }
    };
    let (x0, y0, x1, y1) = (b.0 as i64, b.1 as i64, b.2 as i64, b.3 as i64);
    let w = axis_weights(sigma, 0.0);
    let mut rows = Image::new(image.width, image.height);
    for y in y0..y1 {
        for x in x0..x1 {
            let mut sum = [0.0; 4];
            for &(i, wi) in &w {
                let p = image.at(reflect(x + i, x0, x1), y);
                for c in 0..4 {
                    sum[c] += wi * p[c];
                }
            }
            rows.set(x as usize, y as usize, sum);
        }
    }
    let mut out = Image::new(image.width, image.height);
    for y in y0..y1 {
        for x in x0..x1 {
            let mut sum = [0.0; 4];
            for &(j, wj) in &w {
                let p = rows.at(x, reflect(y + j, y0, y1));
                for c in 0..4 {
                    sum[c] += wj * p[c];
                }
            }
            out.set(x as usize, y as usize, sum.map(clamp01));
        }
    }
    out
}

/// `feGaussianBlur` with `edgeMode="none"`, the same standard deviation on
/// both axes, in texels.
pub fn blur(image: &Image, sigma: f64) -> Image {
    convolve(image, sigma, (0.0, 0.0), false)
}

/// `feOffset`: the picture moved by (dx, dy) texels, resampled by the
/// texel model (linear interpolation).
pub fn offset(image: &Image, dx: f64, dy: f64) -> Image {
    convolve(image, 0.0, (dx, dy), false)
}

/// §13.1.10, literally: the input's alpha blurred, offset, flooded with
/// the colour (`operator="in"`), and the input merged over it.
pub fn drop_shadow(image: &Image, dx: f64, dy: f64, std_dev: f64, color: [f64; 4]) -> Image {
    let blurred = convolve(image, std_dev, (0.0, 0.0), true);
    let moved = offset(&blurred, dx, dy);
    let flood = premultiply(color.map(clamp01));
    let mut out = Image::new(image.width, image.height);
    for y in 0..image.height {
        for x in 0..image.width {
            let s = moved.at(x as i64, y as i64)[3];
            let shadow = flood.map(|f| f * s);
            let p = image.at(x as i64, y as i64);
            let merged: Pixel = std::array::from_fn(|c| p[c] + shadow[c] * (1.0 - p[3]));
            out.set(x, y, merged.map(clamp01));
        }
    }
    out
}

/// A whole chain on an image, step by step.
pub fn apply(image: &Image, functions: &[Function]) -> Image {
    let mut image = image.clone();
    for function in functions {
        image = match *function {
            Function::Blur(sigma) => blur(&image, sigma),
            Function::DropShadow {
                dx,
                dy,
                std_dev,
                color,
            } => drop_shadow(&image, dx, dy, std_dev, color),
            ref pointwise_function => {
                let mut out = image.clone();
                for p in &mut out.pixels {
                    *p = pointwise(pointwise_function, *p).expect("pointwise");
                }
                out
            }
        };
    }
    image
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Against `mpmath.erfc` at 40 digits (mpmath 1.3, run once on
    /// 2026-11-26). The Taylor branch (x < 1.5) cancels terms up to
    /// `e^(x²) ≈ 9.5`, so about 1e-15 absolute in `erf`, 3e-14 relative in
    /// `erfc` near 1.5; the continued fraction holds a few ulps.
    #[test]
    fn erfc_matches_tabulated_values() {
        for (x, want) in [
            (0.0, 1.0),
            (0.5, 0.479_500_122_186_953_46),
            (1.0, 0.157_299_207_050_285_13),
            (1.4999, 0.033_906_748_337_704_729),
            (1.5, 0.033_894_853_524_689_273),
            (2.0, 0.004_677_734_981_047_265_8),
            (3.0, 2.209_049_699_858_544_1e-5),
            (5.0, 1.537_459_794_428_034_9e-12),
            (10.0, 2.088_487_583_762_544_8e-45),
        ] {
            let got = erfc(x);
            let tolerance = if x < 1.5 { 3e-14 } else { 1e-15 };
            assert!(
                ((got - want) / want).abs() < tolerance,
                "erfc({x}) = {got}, want {want}"
            );
        }
        assert!((erfc(-1.0) - (2.0 - 0.15729920705028513)).abs() < 1e-15);
    }

    /// The kernel at σ = 0 is the tent; for σ > 0 its weights sum to 1 at
    /// any shift, and its variance is σ² + 1/6 (box in, box out).
    #[test]
    fn kernel_moments() {
        assert_eq!(kernel_weight(0.0, 0.25), 0.75);
        for sigma in [0.1, 0.5, 1.0, 3.7, 20.0] {
            for shift in [0.0, 0.3, -0.5] {
                let w = axis_weights(sigma, shift);
                let sum: f64 = w.iter().map(|(_, w)| w).sum();
                let mean: f64 = w.iter().map(|(i, w)| (*i as f64 + shift) * w).sum();
                let var: f64 = w
                    .iter()
                    .map(|(i, w)| (*i as f64 + shift).powi(2) * w)
                    .sum::<f64>()
                    - mean * mean;
                assert!((sum - 1.0).abs() < 1e-14, "σ {sigma} sum {sum}");
                assert!(mean.abs() < 1e-12, "σ {sigma} mean {mean}");
                // Sampling a smooth kernel at integers keeps its variance
                // once σ is past a texel or so.
                if sigma >= 1.0 {
                    let want = sigma * sigma + 1.0 / 6.0;
                    assert!((var - want).abs() < 1e-9, "σ {sigma} var {var} want {want}");
                }
            }
        }
    }

    /// The texel model's step response (amendment A1, C1): content 1 for
    /// texels `s ≥ 0`, 0 before; output texel `x` averages `Φ(y/σ)` over
    /// its square `[x, x + 1)`, which is `σ·(ψ((x + 1)/σ) − ψ(x/σ))` with
    /// `ψ(z) = z·Φ(z) + φ(z)`. The summed weights equal it.
    #[test]
    fn step_response_matches_its_closed_form() {
        let psi = |z: f64| z * phi_cdf(z) + (-z * z / 2.0).exp() / (2.0 * PI).sqrt();
        for sigma in [0.4, 1.0, 3.0, 12.0, 60.0] {
            for x in [-20_i64, -3, -1, 0, 1, 4, 25] {
                let reach = (8.6 * sigma + 2.0) as i64;
                let summed: f64 = (0..=x.max(0) + reach)
                    .map(|s| kernel_weight(sigma, (s - x) as f64))
                    .sum();
                let xf = x as f64;
                let closed = sigma * (psi((xf + 1.0) / sigma) - psi(xf / sigma));
                assert!(
                    (summed - closed).abs() < 1e-11,
                    "σ {sigma} x {x}: {summed} vs {closed}"
                );
            }
        }
    }

    /// For large σ, the Simpson weights against the moment series
    /// `G(t)·(1 + He₂(z)/(12σ²) + He₄(z)/(360σ⁴))`, `z = t/σ`.
    #[test]
    fn large_sigma_weights_match_the_moment_series() {
        for sigma in [60.0_f64, 1e3, 1e6, 1e12] {
            for z in [0.0_f64, 0.7, 2.0, 4.5] {
                let t = z * sigma;
                let he2 = z * z - 1.0;
                let he4 = z.powi(4) - 6.0 * z * z + 3.0;
                let series = gaussian(sigma, t)
                    * (1.0 + he2 / (12.0 * sigma * sigma) + he4 / (360.0 * sigma.powi(4)));
                let got = kernel_weight(sigma, t);
                assert!(
                    ((got - series) / series).abs() < 1e-10,
                    "σ {sigma} z {z}: {got} vs {series}"
                );
            }
        }
    }

    /// The tent-Gaussian, integrated numerically with a fine midpoint rule,
    /// equals the closed form.
    #[test]
    fn kernel_weight_matches_numeric_integration() {
        for sigma in [0.3, 1.0, 4.0] {
            for t in [-3.0, -0.7, 0.0, 0.4, 2.5] {
                let n = 200_000;
                let mut sum = 0.0;
                for k in 0..n {
                    let u = -1.0 + 2.0 * (f64::from(k) + 0.5) / f64::from(n);
                    sum += (1.0 - u.abs()) * gaussian(sigma, t - u);
                }
                let numeric = sum * 2.0 / f64::from(n);
                let closed = kernel_weight(sigma, t);
                assert!(
                    (numeric - closed).abs() < 1e-9,
                    "σ {sigma} t {t}: {numeric} vs {closed}"
                );
            }
        }
    }

    /// §13.1 worked values: the identities, and white under grayscale and
    /// sepia (sepia(1) of white is past 1 and clamps).
    #[test]
    fn pointwise_identities_and_white() {
        let p = [0.3, 0.2, 0.1, 0.5];
        for f in [
            Function::Grayscale(0.0),
            Function::Sepia(0.0),
            Function::Saturate(1.0),
            Function::HueRotate(0.0),
            Function::Invert(0.0),
            Function::Opacity(1.0),
            Function::Brightness(1.0),
            Function::Contrast(1.0),
        ] {
            let got = pointwise(&f, p).unwrap();
            for c in 0..4 {
                assert!((got[c] - p[c]).abs() < 1e-12, "{f:?}: {got:?}");
            }
        }
        let white = [1.0, 1.0, 1.0, 1.0];
        // §13.1.2's third row at amount 1: 0.272 + 0.534 + 0.131.
        let sepia = pointwise(&Function::Sepia(1.0), white).unwrap();
        assert_eq!(&sepia[..2], &[1.0, 1.0]);
        assert!(
            (sepia[2] - 0.937).abs() < 1e-15 && sepia[3] == 1.0,
            "{sepia:?}"
        );
        let gray = pointwise(&Function::Grayscale(1.0), [1.0, 0.0, 0.0, 1.0]).unwrap();
        assert!((gray[0] - 0.2126).abs() < 1e-15 && (gray[2] - 0.2126).abs() < 1e-15);
    }

    /// The literal shadow chain on a single opaque texel with no blur and
    /// an integer offset.
    #[test]
    fn drop_shadow_of_one_texel() {
        let mut image = Image::new(4, 4);
        image.set(1, 1, [0.5, 0.0, 0.0, 0.5]);
        let out = drop_shadow(&image, 1.0, 1.0, 0.0, [0.0, 0.0, 1.0, 0.5]);
        // The shadow alone: blue at alpha 0.25.
        assert_eq!(out.at(2, 2), [0.0, 0.0, 0.25, 0.25]);
        // The content over nothing.
        assert_eq!(out.at(1, 1), [0.5, 0.0, 0.0, 0.5]);
    }
}
