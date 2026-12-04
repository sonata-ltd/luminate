//! An independent `f64` reference for a composite: a texture read under a
//! projective map, its quad's edge ramp, its rounded mask or a pane it is cut
//! to, and the result drawn over a white page, in either backend's blending
//! space (D62). Typed from the documented contract (`resample.rs`'s and
//! `composite.wgsl`'s rustdoc: the kernels, their integer-phase fold and
//! clamping, the one-device-pixel ramps measured through the map's Jacobian,
//! the sample held to a premultiplied colour) and the CSS transform
//! functions; it shares no code with the renderer.
//!
//! What is exact and what may round: every value here is the exact `f64`
//! one; each step the backend STORES in 8 bits may hold either 8-bit value
//! around it, as [`super::stored`]. wgpu stores once (its sample, coverage
//! and blend are float, the target sRGB). tiny-skia stores the resampled
//! raster as straight 8-bit RGBA (`resample::write_straight`), then
//! premultiplies it and draws it source-over in 8 bits: three stores,
//! enumerated in [`Expected::range`].
#![allow(
    dead_code,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::many_single_char_names,
    clippy::suboptimal_flops
)]

use super::{Space, stored};

/// A homography, row-major: `x' = (h0·x + h1·y + h2) / w`,
/// `y' = (h3·x + h4·y + h5) / w`, `w = h6·x + h7·y + h8`.
pub(crate) type H = [f64; 9];

pub(crate) const IDENTITY: H = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];

/// `a ∘ b`: `b` first.
pub(crate) fn then(a: H, b: H) -> H {
    let mut out = [0.0; 9];
    for r in 0..3 {
        for c in 0..3 {
            out[r * 3 + c] = a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c];
        }
    }
    out
}

pub(crate) fn translate(x: f64, y: f64) -> H {
    [1.0, 0.0, x, 0.0, 1.0, y, 0.0, 0.0, 1.0]
}

pub(crate) fn scale(x: f64, y: f64) -> H {
    [x, 0.0, 0.0, 0.0, y, 0.0, 0.0, 0.0, 1.0]
}

/// CSS `rotate(deg)`, y pointing down: clockwise on screen.
pub(crate) fn rotate(degrees: f64) -> H {
    let (s, c) = degrees.to_radians().sin_cos();
    [c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0]
}

/// `m` about `(x, y)`: moved there, applied, moved back.
pub(crate) fn around(m: H, x: f64, y: f64) -> H {
    then(translate(x, y), then(m, translate(-x, -y)))
}

/// A 4 × 4 CSS matrix (row-major, column vectors) seen on the plane z = 0:
/// rows and columns x, y, w.
pub(crate) fn plane(m: [[f64; 4]; 4]) -> H {
    let i = [0, 1, 3];
    let mut out = [0.0; 9];
    for (r, &mr) in i.iter().enumerate() {
        for (c, &mc) in i.iter().enumerate() {
            out[r * 3 + c] = m[mr][mc];
        }
    }
    out
}

pub(crate) fn mul4(a: [[f64; 4]; 4], b: [[f64; 4]; 4]) -> [[f64; 4]; 4] {
    let mut out = [[0.0; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            out[r][c] = (0..4).map(|k| a[r][k] * b[k][c]).sum();
        }
    }
    out
}

/// CSS Transforms 2 §12: `perspective(d)`.
pub(crate) fn perspective(d: f64) -> [[f64; 4]; 4] {
    let mut m = identity4();
    m[3][2] = -1.0 / d;
    m
}

/// CSS `rotateX(deg)`.
pub(crate) fn rotate_x(degrees: f64) -> [[f64; 4]; 4] {
    let (s, c) = degrees.to_radians().sin_cos();
    let mut m = identity4();
    m[1][1] = c;
    m[1][2] = -s;
    m[2][1] = s;
    m[2][2] = c;
    m
}

/// CSS `rotateY(deg)`.
pub(crate) fn rotate_y(degrees: f64) -> [[f64; 4]; 4] {
    let (s, c) = degrees.to_radians().sin_cos();
    let mut m = identity4();
    m[0][0] = c;
    m[0][2] = s;
    m[2][0] = -s;
    m[2][2] = c;
    m
}

pub(crate) fn identity4() -> [[f64; 4]; 4] {
    let mut m = [[0.0; 4]; 4];
    for (i, row) in m.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    m
}

pub(crate) fn invert(h: H) -> H {
    let [a, b, c, d, e, f, g, i, k] = h;
    let det = a * (e * k - f * i) - b * (d * k - f * g) + c * (d * i - e * g);
    [
        (e * k - f * i) / det,
        (c * i - b * k) / det,
        (b * f - c * e) / det,
        (f * g - d * k) / det,
        (a * k - c * g) / det,
        (c * d - a * f) / det,
        (d * i - e * g) / det,
        (b * g - a * i) / det,
        (a * e - b * d) / det,
    ]
}

/// The point `h` maps `(x, y)` to and its `w`.
pub(crate) fn apply(h: H, (x, y): (f64, f64)) -> (f64, f64, f64) {
    let w = h[6] * x + h[7] * y + h[8];
    (
        (h[0] * x + h[1] * y + h[2]) / w,
        (h[3] * x + h[4] * y + h[5]) / w,
        w,
    )
}

/// `∂(x', y') / ∂(x, y)` at `(x, y)`: `[[∂x'/∂x, ∂x'/∂y], [∂y'/∂x, ∂y'/∂y]]`.
pub(crate) fn jacobian(h: H, (x, y): (f64, f64)) -> [[f64; 2]; 2] {
    let (u, v, w) = apply(h, (x, y));
    [
        [(h[0] - u * h[6]) / w, (h[1] - u * h[7]) / w],
        [(h[3] - v * h[6]) / w, (h[4] - v * h[7]) / w],
    ]
}

/// A rectangle `[x, y, width, height]`.
pub(crate) type Rect = [f64; 4];

/// The reconstruction kernels (`resample::Kernel`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kernel {
    Bilinear,
    CatmullRom,
}

/// A texture: premultiplied texels as stored (bytes), read in a space.
#[derive(Clone, Debug)]
pub(crate) struct Texture {
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) texels: Vec<[u8; 4]>,
}

impl Texture {
    /// `width × height` transparent texels.
    pub(crate) fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            texels: vec![[0; 4]; width * height],
        }
    }

    /// Fills `[x0, x1) × [y0, y1)` with an opaque colour.
    pub(crate) fn fill(&mut self, x0: usize, y0: usize, x1: usize, y1: usize, rgb: [u8; 3]) {
        for y in y0..y1 {
            for x in x0..x1 {
                self.texels[y * self.width + x] = [rgb[0], rgb[1], rgb[2], 255];
            }
        }
    }

    /// The texel at `(x, y)`, clamped to the texture, as premultiplied
    /// values of `space` (alpha linear in both: it is coverage).
    fn texel(&self, space: Space, x: i64, y: i64) -> [f64; 4] {
        let x = x.clamp(0, self.width as i64 - 1) as usize;
        let y = y.clamp(0, self.height as i64 - 1) as usize;
        let t = self.texels[y * self.width + x];
        let c = |b: u8| space.of_encoded(f64::from(b) / 255.0);
        [c(t[0]), c(t[1]), c(t[2]), f64::from(t[3]) / 255.0]
    }

    /// The texture reconstructed at `(x, y)`, in texels from its top-left
    /// corner (centres at half integers), clamped to its grid as the
    /// kernels clamp; then held to a premultiplied colour.
    pub(crate) fn sample(&self, space: Space, kernel: Kernel, x: f64, y: f64) -> [f64; 4] {
        let (gw, gh) = (self.width as f64, self.height as f64);
        let mut out = [0.0; 4];
        let mut add = |tx: i64, ty: i64, weight: f64| {
            if weight == 0.0 {
                return;
            }
            let t = self.texel(space, tx, ty);
            for c in 0..4 {
                out[c] += t[c] * weight;
            }
        };
        match kernel {
            Kernel::Bilinear => {
                let x = x.clamp(0.5, (gw - 0.5).max(0.5)) - 0.5;
                let y = y.clamp(0.5, (gh - 0.5).max(0.5)) - 0.5;
                let (x0, y0) = (x.floor(), y.floor());
                let (fx, fy) = (x - x0, y - y0);
                let (x0, y0) = (x0 as i64, y0 as i64);
                for (tx, wx) in [(x0, 1.0 - fx), (x0 + 1, fx)] {
                    for (ty, wy) in [(y0, 1.0 - fy), (y0 + 1, fy)] {
                        add(tx, ty, wx * wy);
                    }
                }
            }
            Kernel::CatmullRom => {
                // The continuous coordinate (centres at integers) and the
                // shader's integer-phase test: within 0.01 of a centre the
                // axis keeps only its central pair, renormalised.
                let phase = |p: f64| {
                    let c = p - 0.5;
                    let f = c - c.floor();
                    (c, !(0.01..=0.99).contains(&f))
                };
                let taps = |c: f64, near: bool, last: i64| -> [(i64, f64); 4] {
                    let base = c.floor();
                    let f = c - base;
                    let b = base as i64;
                    let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
                    let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
                    let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
                    let w3 = f * f * (-0.5 + 0.5 * f);
                    let w = if near {
                        [0.0, w1 / (w1 + w2), w2 / (w1 + w2), 0.0]
                    } else {
                        [w0, w1, w2, w3]
                    };
                    std::array::from_fn(|i| ((b - 1 + i as i64).clamp(0, last), w[i]))
                };
                let (lx, ly) = (gw.ceil() as i64 - 1, gh.ceil() as i64 - 1);
                let (cx, nx) = phase(x);
                let (cy, ny) = phase(y);
                if nx && ny {
                    add(
                        (cx.round() as i64).clamp(0, lx),
                        (cy.round() as i64).clamp(0, ly),
                        1.0,
                    );
                } else {
                    for (tx, wx) in taps(cx, nx, lx) {
                        for (ty, wy) in taps(cy, ny, ly) {
                            add(tx, ty, wx * wy);
                        }
                    }
                }
            }
        }
        // Held to a premultiplied colour (a Catmull-Rom lobe rings).
        let a = out[3].clamp(0.0, 1.0);
        [
            out[0].clamp(0.0, a),
            out[1].clamp(0.0, a),
            out[2].clamp(0.0, a),
            a,
        ]
    }
}

/// CSS's radii clamp: scaled down together until no two on one side
/// overlap. `radii` top-left, top-right, bottom-right, bottom-left.
pub(crate) fn clamp_radii(width: f64, height: f64, radii: [f64; 4]) -> [f64; 4] {
    let r = radii.map(|r| r.max(0.0));
    let mut f = 1.0_f64;
    for (length, a, b) in [
        (width, r[0], r[1]),
        (width, r[3], r[2]),
        (height, r[0], r[3]),
        (height, r[1], r[2]),
    ] {
        if a + b > length {
            f = f.min(length / (a + b));
        }
    }
    r.map(|r| r * f)
}

/// How much of a device pixel a rounded rectangle of `size` covers at
/// `(x, y)` (its own units, from its top-left), `j` the Jacobian from device
/// pixels to those units: `½ − d`, clamped, with `d` the signed distance on
/// screen — inside, the largest of the four sides' distances, each turned
/// into device pixels along its normal (`/ |∇|` of that coordinate);
/// outside, the distance on screen to the nearest point of the box; in a
/// corner's square, the arc's distance turned into device pixels along the
/// arc's normal (`d / |Jᵀn|`), the farthest of these.
pub(crate) fn rounded_coverage(
    (x, y): (f64, f64),
    (width, height): (f64, f64),
    radii: [f64; 4],
    j: [[f64; 2]; 2],
) -> f64 {
    let [tl, tr, br, bl] = clamp_radii(width, height, radii);
    let det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
    if det == 0.0 || !det.is_finite() {
        return 0.0;
    }
    let across_x = j[0][0].hypot(j[0][1]);
    let across_y = j[1][0].hypot(j[1][1]);
    let inside = (-x / across_x)
        .max((x - width) / across_x)
        .max(-y / across_y)
        .max((y - height) / across_y);
    let mut distance = if inside <= 0.0 {
        inside
    } else {
        // A shape-space vector on screen: J⁻¹ v.
        let on_screen = |dx: f64, dy: f64| {
            (
                (j[1][1] * dx - j[0][1] * dy) / det,
                (-j[1][0] * dx + j[0][0] * dy) / det,
            )
        };
        let corners = [(0.0, 0.0), (width, 0.0), (width, height), (0.0, height)];
        (0..4)
            .map(|i| {
                let (from, to) = (corners[i], corners[(i + 1) % 4]);
                let side = on_screen(to.0 - from.0, to.1 - from.1);
                let away = on_screen(x - from.0, y - from.1);
                let length2 = side.0 * side.0 + side.1 * side.1;
                let along = if length2 > 0.0 {
                    ((away.0 * side.0 + away.1 * side.1) / length2).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                (away.0 - along * side.0).hypot(away.1 - along * side.1)
            })
            .fold(f64::INFINITY, f64::min)
    };
    let arcs = [
        (tl, tl, tl, x < tl && y < tl),
        (tr, width - tr, tr, x > width - tr && y < tr),
        (
            br,
            width - br,
            height - br,
            x > width - br && y > height - br,
        ),
        (bl, bl, height - bl, x < bl && y > height - bl),
    ];
    for (radius, cx, cy, within) in arcs {
        if radius > 0.0 && within {
            let (ax, ay) = (x - cx, y - cy);
            let reach = ax.hypot(ay);
            if reach > 0.0 {
                let (nx, ny) = (ax / reach, ay / reach);
                // Jᵀ n: the shape-space normal's change per device pixel.
                let per_pixel = (j[0][0] * nx + j[1][0] * ny).hypot(j[0][1] * nx + j[1][1] * ny);
                distance = distance.max((reach - radius) / per_pixel);
            }
        }
    }
    (0.5 - distance).clamp(0.0, 1.0)
}

/// A composite of `texture` laid out over `bounds` (local units; the
/// texture's grid spans it), placed by `to_local` (device to local), its
/// quad's edges ramping one device pixel wide, optionally cut to a rounded
/// `corners` shape.
#[derive(Clone, Debug)]
pub(crate) struct Composite {
    pub(crate) to_local: H,
    pub(crate) bounds: Rect,
    pub(crate) texture: Texture,
    pub(crate) kernel: Kernel,
    pub(crate) corners: Option<(Rect, [f64; 4])>,
}

impl Composite {
    /// D83 (composition runs, finish pass RUNSON): the one sample of the
    /// composite at device pixel `(px, py)`, its centre mapped into the
    /// texture (premultiplied, in `space`), whatever covers the pixel; `None`
    /// behind the eye. Coverage is then the exact area (`coverage_reference`).
    pub(crate) fn sample_at(&self, space: Space, px: u32, py: u32) -> Option<[f64; 4]> {
        let centre = (f64::from(px) + 0.5, f64::from(py) + 0.5);
        let (lx, ly, w) = apply(self.to_local, centre);
        if w <= 0.0 {
            return None;
        }
        let [bx, by, bw, bh] = self.bounds;
        let tx = (lx - bx) * self.texture.width as f64 / bw;
        let ty = (ly - by) * self.texture.height as f64 / bh;
        Some(self.texture.sample(space, self.kernel, tx, ty))
    }

    /// The exact premultiplied colour (in `space`) and coverage the
    /// composite draws on device pixel `(px, py)`; `None` where it draws
    /// nothing.
    pub(crate) fn at(&self, space: Space, px: u32, py: u32) -> Option<([f64; 4], f64)> {
        let centre = (f64::from(px) + 0.5, f64::from(py) + 0.5);
        let (lx, ly, w) = apply(self.to_local, centre);
        if w <= 0.0 {
            return None;
        }
        let j = jacobian(self.to_local, centre);
        let edge = (1.0 / j[0][0].hypot(j[0][1]), 1.0 / j[1][0].hypot(j[1][1]));
        let [bx, by, bw, bh] = self.bounds;
        let ramp = |v: f64| (0.5 + v).clamp(0.0, 1.0);
        let mut coverage =
            ramp((lx - bx).min(bx + bw - lx) * edge.0) * ramp((ly - by).min(by + bh - ly) * edge.1);
        if let Some(([sx, sy, sw, sh], radii)) = self.corners {
            coverage *= rounded_coverage((lx - sx, ly - sy), (sw, sh), radii, j);
        }
        if coverage <= 0.0 {
            return None;
        }
        let tx = (lx - bx) * self.texture.width as f64 / bw;
        let ty = (ly - by) * self.texture.height as f64 / bh;
        Some((self.texture.sample(space, self.kernel, tx, ty), coverage))
    }
}

/// What a backend may store for one channel of a pixel where a sample
/// `colour` (premultiplied, `space`) at `coverage` is drawn over white.
pub(crate) fn over_white(space: Space, colour: f64, alpha: f64, coverage: f64) -> (u8, u8) {
    match space {
        Space::Linear => {
            let v = colour * coverage + (1.0 - alpha * coverage);
            stored(space.to_encoded(v) * 255.0)
        }
        Space::Encoded => {
            // `write_straight`: straight colour and alpha, each stored;
            // then premultiplied (stored) and drawn over white, whose
            // source-over is exact: `P + 255 − A`.
            let a = alpha * coverage * 255.0;
            if a <= 0.0 {
                return (255, 255);
            }
            let s = (colour / alpha * 255.0).min(255.0);
            let (s0, s1) = stored(s);
            let (a0, a1) = stored(a);
            let (mut lo, mut hi) = (u8::MAX, u8::MIN);
            for sv in [s0, s1] {
                for av in [a0, a1] {
                    let (p0, p1) = stored(f64::from(sv) * f64::from(av) / 255.0);
                    for p in [p0, p1] {
                        let out = (u16::from(p) + 255 - u16::from(av)).min(255) as u8;
                        lo = lo.min(out);
                        hi = hi.max(out);
                    }
                }
            }
            (lo, hi)
        }
    }
}

/// Every pixel of an RGBA `shot` (`width` wide) against `expect`: the exact
/// colour and coverage drawn there over white (`None`: nothing, so white).
/// Returns the failures, at most `limit` described, and their count.
pub(crate) fn check(
    shot: &[u8],
    width: u32,
    space: Space,
    expect: impl Fn(u32, u32) -> Option<([f64; 4], f64)>,
    limit: usize,
) -> (usize, Vec<String>) {
    let height = (shot.len() / 4) as u32 / width;
    let (mut count, mut first) = (0, Vec::new());
    for y in 0..height {
        for x in 0..width {
            let at = ((y * width + x) * 4) as usize;
            let want: [(u8, u8); 3] = match expect(x, y) {
                None => [(255, 255); 3],
                Some((c, coverage)) => {
                    std::array::from_fn(|i| over_white(space, c[i], c[3], coverage))
                }
            };
            let got = &shot[at..at + 3];
            if (0..3).any(|i| !(want[i].0..=want[i].1).contains(&got[i])) {
                count += 1;
                if first.len() < limit {
                    first.push(format!(
                        "({x}, {y}) {got:?} want {want:?} [{}]",
                        expect(x, y).map_or("white".into(), |(c, k)| format!(
                            "{:.4} {:.4} {:.4} {:.4} cov {k:.4}",
                            c[0], c[1], c[2], c[3]
                        ))
                    ));
                }
            }
        }
    }
    (count, first)
}

/// [`check`] against the composition runs' contract (D77/D93, D83; finish
/// pass RUNSON): each pixel's coverage is the EXACT area of the composite's
/// rounded footprint — its box `shape` with corner `radius`, under `h` (the
/// map to device pixels, rounded once to `f32` as declared) — from the
/// independent `coverage_reference`; its colour is the one centre sample
/// (`Composite::sample_at`).
#[cfg(workspace_reference_tests)]
pub(crate) fn check_exact_area(
    shot: &[u8],
    width: u32,
    space: Space,
    composite: &Composite,
    h: H,
    shape: [f32; 4],
    radius: f32,
) -> (usize, Vec<String>) {
    let mut matrix = [0.0_f32; 16];
    for (index, entry) in [
        (0, 0),
        (1, 3),
        (3, 6),
        (4, 1),
        (5, 4),
        (7, 7),
        (12, 2),
        (13, 5),
        (15, 8),
    ] {
        #[allow(clippy::cast_possible_truncation)] // declared in `f32`
        let value = h[entry] as f32;
        matrix[index] = value;
    }
    matrix[10] = 1.0;
    let mut plane = coverage_reference::Plane::new(matrix, shape);
    plane.radii = [[radius, radius]; 4];
    check(
        shot,
        width,
        space,
        |x, y| {
            let (lo, hi) =
                coverage_reference::coverage(&plane, 1.0, x.cast_signed(), y.cast_signed(), 10)
                    .expect("the reference evaluates the plane");
            let area = (lo + hi) / coverage_reference::Q::from_integer(2.into());
            let area = num_traits::ToPrimitive::to_f64(&area).unwrap_or(0.0);
            (area > 0.0)
                .then(|| composite.sample_at(space, x, y).map(|c| (c, area)))
                .flatten()
        },
        6,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_css_card_swings_as_the_spec_says() {
        // perspective(100px) rotateY(40deg): x = -20 comes 12.9 px nearer,
        // so it is drawn 100/87.1 farther out.
        let h = plane(mul4(perspective(100.0), rotate_y(40.0)));
        let (x, _, w) = apply(h, (-20.0, 0.0));
        assert!((w - (1.0 - 20.0 * 40f64.to_radians().sin() / 100.0)).abs() < 1e-12);
        assert!((x + 20.0 * 40f64.to_radians().cos() / w).abs() < 1e-12);
    }

    #[test]
    fn the_inverse_undoes_the_map() {
        let h = around(then(rotate(17.0), translate(0.3, 0.6)), 40.0, 40.0);
        let (x, y, _) = apply(h, (12.0, 7.5));
        let (u, v, _) = apply(invert(h), (x, y));
        assert!((u - 12.0).abs() < 1e-12 && (v - 7.5).abs() < 1e-12);
    }

    #[test]
    fn coverage_ramps_one_pixel_and_arcs_cut_corners() {
        let j = [[1.0, 0.0], [0.0, 1.0]];
        assert!((rounded_coverage((0.0, 5.0), (10.0, 10.0), [0.0; 4], j) - 0.5).abs() < 1e-12);
        // A stretched shape: one local unit is ten device pixels across x.
        let j = [[0.1, 0.0], [0.0, 1.0]];
        assert!((rounded_coverage((0.05, 5.0), (4.0, 10.0), [0.0; 4], j) - 1.0).abs() < 1e-12);
        // A corner's centre-diagonal point outside the arc is cut.
        let j = [[1.0, 0.0], [0.0, 1.0]];
        assert_eq!(rounded_coverage((0.5, 0.5), (40.0, 40.0), [8.0; 4], j), 0.0);
    }
}
