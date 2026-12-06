//! The pointwise functions as 4×5 colour matrices on unpremultiplied
//! `(R, G, B, A, 1)`, and their exact fusion.
//!
//! Every function but `blur()` and `drop-shadow()` is an affine map of the
//! unpremultiplied colour, typed from Filter Effects 1 §13.1, §9.6 and
//! §9.7:
//!
//! - `grayscale(a)`: §13.1.1, `k = 1 − min(a, 1)`, luminance 0.2126 /
//!   0.7152 / 0.0722;
//! - `sepia(a)`: §13.1.2;
//! - `saturate(s)`: §9.6 `type="saturate"`, luminance **0.213 / 0.715 /
//!   0.072** (not grayscale's: the text uses both sets);
//! - `hue-rotate(θ)`: §9.6's three 3-decimal matrices. The prose's worked
//!   "a00 = 0.2127 + cos·0.7873 − sin·0.2127" contradicts the matrix it
//!   summarises; the matrix is used (and Chromium matches it);
//! - `invert(a)`: the table `[a, 1 − a]`, so `C′ = a + (1 − 2a)·C`;
//! - `opacity(a)`: the alpha table `[0, a]`, so `A′ = a·A`;
//! - `brightness(b)`: `C′ = b·C`; `contrast(c)`: `C′ = c·C + ½ − ½c`.
//!
//! No function moves alpha off 0 (`A′` never has a constant term), so a
//! transparent texel stays transparent whatever its stored colour.
//!
//! **Fusion.** The spec clamps after every function (§9.1), and browsers
//! do (`brightness(2) brightness(0.5)` is not the identity). A clamp
//! between two matrices can be dropped only where it is an identity: where
//! the first maps every possible input, `[0, 1]⁴`, into `[0, 1]⁴`. An
//! affine map's extremes over a box sit at its vertices, so per output
//! component the range is the constant plus the negative coefficients'
//! sum to the constant plus the positive ones' — exact, no sampling.
//! [`fuse`] keeps a running bound on how far the fused product can stray
//! from the clamped sequence and starts a new stage (with its clamp) before
//! that bound passes the internal fusion slack (`1e-9`).

use super::Filter;

/// The most a fused stage may differ from the clamped sequence it
/// replaces, in colour units (`1e-9`, a quarter of a millionth of an 8-bit
/// step): what dropping a clamp that `f64` cannot prove to be exact (a row
/// summing to `1 + 2⁻⁵²`, say) is allowed to cost.
pub(crate) const FUSION_SLACK: f64 = 1e-9;

/// A 4×5 colour matrix on unpremultiplied `(R, G, B, A, 1)`, row by row:
/// output component `i` is `Σⱼ m[i][j]·in[j] + m[i][4]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ColorMatrix([[f64; 5]; 4]);

impl ColorMatrix {
    /// The identity.
    pub const IDENTITY: Self = Self([
        [1.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0, 0.0],
    ]);

    /// A matrix from its rows.
    #[must_use]
    pub const fn new(rows: [[f64; 5]; 4]) -> Self {
        Self(rows)
    }

    /// Its rows.
    #[must_use]
    pub fn rows(&self) -> &[[f64; 5]; 4] {
        &self.0
    }

    /// The matrix of a pointwise function at its used value; `None` for
    /// `blur()` and `drop-shadow()`.
    #[must_use]
    pub fn of(filter: &Filter) -> Option<Self> {
        let diagonal = |c: f64, bias: f64, alpha: f64| {
            Self([
                [c, 0.0, 0.0, 0.0, bias],
                [0.0, c, 0.0, 0.0, bias],
                [0.0, 0.0, c, 0.0, bias],
                [0.0, 0.0, 0.0, alpha, 0.0],
            ])
        };
        let three = |m: [[f64; 3]; 3]| {
            Self([
                [m[0][0], m[0][1], m[0][2], 0.0, 0.0],
                [m[1][0], m[1][1], m[1][2], 0.0, 0.0],
                [m[2][0], m[2][1], m[2][2], 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0, 0.0],
            ])
        };
        Some(match super::used(*filter) {
            Filter::Grayscale(a) => {
                let k = 1.0 - f64::from(a);
                three([
                    [
                        0.2126 + 0.7874 * k,
                        0.7152 - 0.7152 * k,
                        0.0722 - 0.0722 * k,
                    ],
                    [
                        0.2126 - 0.2126 * k,
                        0.7152 + 0.2848 * k,
                        0.0722 - 0.0722 * k,
                    ],
                    [
                        0.2126 - 0.2126 * k,
                        0.7152 - 0.7152 * k,
                        0.0722 + 0.9278 * k,
                    ],
                ])
            }
            Filter::Sepia(a) => {
                let k = 1.0 - f64::from(a);
                three([
                    [0.393 + 0.607 * k, 0.769 - 0.769 * k, 0.189 - 0.189 * k],
                    [0.349 - 0.349 * k, 0.686 + 0.314 * k, 0.168 - 0.168 * k],
                    [0.272 - 0.272 * k, 0.534 - 0.534 * k, 0.131 + 0.869 * k],
                ])
            }
            Filter::Saturate(s) => {
                let s = f64::from(s);
                three([
                    [0.213 + 0.787 * s, 0.715 - 0.715 * s, 0.072 - 0.072 * s],
                    [0.213 - 0.213 * s, 0.715 + 0.285 * s, 0.072 - 0.072 * s],
                    [0.213 - 0.213 * s, 0.715 - 0.715 * s, 0.072 + 0.928 * s],
                ])
            }
            Filter::HueRotate(angle) => {
                // Reduced in f64 before the trigonometry: any turn count
                // keeps its precision; the leaf itself is never normalised.
                let (sin, cos) = f64::from(angle.0).rem_euclid(360.0).to_radians().sin_cos();
                let base = [0.213, 0.715, 0.072];
                let by_cos = [
                    [0.787, -0.715, -0.072],
                    [-0.213, 0.285, -0.072],
                    [-0.213, -0.715, 0.928],
                ];
                let by_sin = [
                    [-0.213, -0.715, 0.928],
                    [0.143, 0.140, -0.283],
                    [-0.787, 0.715, 0.072],
                ];
                three(std::array::from_fn(|i| {
                    std::array::from_fn(|j| base[j] + cos * by_cos[i][j] + sin * by_sin[i][j])
                }))
            }
            Filter::Invert(a) => {
                let a = f64::from(a);
                diagonal(1.0 - 2.0 * a, a, 1.0)
            }
            Filter::Opacity(a) => diagonal(1.0, 0.0, f64::from(a)),
            Filter::Brightness(b) => diagonal(f64::from(b), 0.0, 1.0),
            Filter::Contrast(c) => {
                let c = f64::from(c);
                diagonal(c, 0.5 - 0.5 * c, 1.0)
            }
            Filter::Blur(_) | Filter::DropShadow(_) => return None,
        })
    }

    /// `next` applied after `self`: the product `next · self`.
    #[must_use]
    pub fn then(&self, next: &Self) -> Self {
        let (m, n) = (&self.0, &next.0);
        Self(std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                let linear: f64 = (0..4).map(|k| n[i][k] * m[k][j]).sum();
                if j == 4 { linear + n[i][4] } else { linear }
            })
        }))
    }

    /// The matrix applied to an unpremultiplied colour, unclamped.
    #[must_use]
    pub fn apply(&self, color: [f64; 4]) -> [f64; 4] {
        self.0.map(|row| {
            row[0] * color[0] + row[1] * color[1] + row[2] * color[2] + row[3] * color[3] + row[4]
        })
    }

    /// How far the image of `[0, 1]⁴` reaches outside `[0, 1]` in any
    /// component: 0 when the matrix maps every possible input into range.
    /// Exact: per output, the extremes sit at the cube's vertices, the
    /// constant plus the negative or the positive coefficients.
    #[must_use]
    pub fn overshoot(&self) -> f64 {
        self.0
            .iter()
            .map(|row| {
                let low = row[4] + row[..4].iter().map(|c| c.min(0.0)).sum::<f64>();
                let high = row[4] + row[..4].iter().map(|c| c.max(0.0)).sum::<f64>();
                (-low).max(high - 1.0).max(0.0)
            })
            .fold(0.0, f64::max)
    }

    /// The largest absolute row sum of the linear part: how much the
    /// matrix can magnify a change of its input (∞-norm).
    #[must_use]
    pub fn gain(&self) -> f64 {
        self.0
            .iter()
            .map(|row| row[..4].iter().map(|c| c.abs()).sum::<f64>())
            .fold(0.0, f64::max)
    }

    /// The ∞-norm of the matrix as an affine map on `[c, 1]`: the largest
    /// absolute row sum including the constant, and at least 1 (the
    /// homogeneous row). Bounds how much a product of matrices can grow
    /// (D1: the `f64` rounding of fused stages).
    #[must_use]
    pub fn affine_norm(&self) -> f64 {
        self.0
            .iter()
            .map(|row| row.iter().map(|c| c.abs()).sum::<f64>())
            .fold(1.0, f64::max)
    }

    /// The largest coefficient difference from the identity.
    #[must_use]
    pub fn distance_from_identity(&self) -> f64 {
        self.0
            .iter()
            .zip(&Self::IDENTITY.0)
            .flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x - y).abs()))
            .fold(0.0, f64::max)
    }

    /// The coefficients rounded to `f32`, row by row: what the backends
    /// multiply by.
    #[must_use]
    pub fn to_f32(&self) -> [f32; 20] {
        std::array::from_fn(|k| self.0[k / 5][k % 5] as f32)
    }
}

/// A run of pointwise functions' matrices as stages, each applied and then
/// clamped: neighbours fused wherever the clamp between them is provably
/// an identity, and stages next to the identity dropped, while the result
/// stays within the internal fusion slack (`1e-9`) of the clamped sequence.
///
/// The accounting is rigorous (in exact arithmetic on these `f64`
/// matrices): dropping the clamp after matrix `k` moves the value by at
/// most its overshoot, which every later matrix magnifies by at most its
/// gain (clamps never magnify); dropping a stage `p` moves an in-range
/// value by at most `5·|p − I|`, magnified likewise. Each saving is taken
/// while the total stays within the slack.
#[must_use]
pub fn fuse(matrices: &[ColorMatrix]) -> Vec<ColorMatrix> {
    let n = matrices.len();
    // after[k]: the most everything after matrix k magnifies an error.
    let mut after = vec![1.0_f64; n];
    for k in (0..n.saturating_sub(1)).rev() {
        after[k] = after[k + 1] * matrices[k + 1].gain();
    }
    let mut spent = 0.0_f64;
    // (product, index of its last matrix)
    let mut stages: Vec<(ColorMatrix, usize)> = Vec::with_capacity(n);
    for (k, m) in matrices.iter().enumerate() {
        if let Some((product, last)) = stages.last_mut() {
            let cost = matrices[*last].overshoot() * after[*last];
            if spent + cost <= FUSION_SLACK {
                spent += cost;
                *product = product.then(m);
                *last = k;
                continue;
            }
        }
        stages.push((*m, k));
    }
    stages.retain(|(product, last)| {
        let cost = 5.0 * product.distance_from_identity() * after[*last];
        let drop = spent + cost <= FUSION_SLACK;
        if drop {
            spent += cost;
        }
        !drop
    });
    stages.into_iter().map(|(product, _)| product).collect()
}

/// A run of colour matrices as one pass: on a premultiplied texel,
/// unpremultiply (alpha 0 reads as transparent black), then every stage
/// with its clamp, then premultiply.
#[derive(Debug, Clone, PartialEq)]
pub struct MatrixPass {
    stages: Vec<[f32; 20]>,
}

impl MatrixPass {
    pub(crate) fn new(stages: Vec<[f32; 20]>) -> Self {
        Self { stages }
    }

    /// The stages' coefficients, row by row, in order.
    #[must_use]
    pub fn stages(&self) -> &[[f32; 20]] {
        &self.stages
    }

    /// The pass on one premultiplied texel, in `f32`, in the order the
    /// shader runs it.
    #[must_use]
    pub fn apply(&self, texel: [f32; 4]) -> [f32; 4] {
        let unit = |v: f32| v.clamp(0.0, 1.0);
        let alpha = unit(texel[3]);
        let mut c = if alpha > 0.0 {
            [
                unit(texel[0] / alpha),
                unit(texel[1] / alpha),
                unit(texel[2] / alpha),
                alpha,
            ]
        } else {
            [0.0; 4]
        };
        for m in &self.stages {
            let row = |i: usize| {
                m[i * 5] * c[0]
                    + m[i * 5 + 1] * c[1]
                    + m[i * 5 + 2] * c[2]
                    + m[i * 5 + 3] * c[3]
                    + m[i * 5 + 4]
            };
            c = [unit(row(0)), unit(row(1)), unit(row(2)), unit(row(3))];
        }
        [c[0] * c[3], c[1] * c[3], c[2] * c[3], c[3]]
    }
}
