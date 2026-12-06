//! Review round 6, findings 5 and 6 and their class: a rounded
//! rectangle's coverage over the whole `f32` range of sizes and radii —
//! tiny, huge, `f32::MAX`, unequal per corner, elliptic — against an
//! independent `f64` reference, the box-filtered area of the rounded
//! rectangle (CSS Backgrounds 3 radii, "Overlapping Curves" scaling),
//! through `paint::coverage` itself and through the public renderer on
//! both backends.
//!
//! The stated tolerance, per pixel (or per square at `paint::coverage`'s
//! level), as a share of its area:
//!
//! - [`BASE`] everywhere: the corner model's own error — since round 7
//!   the area of the square the corner cuts away, its two arc bands each
//!   integrated by three Gauss–Legendre points, at most 3·10⁻⁵ (a band
//!   one interval across its whole 45°) plus `f32` rounding; measured over
//!   5000 + 5000 random shapes, worst 4.8·10⁻⁵, the same by a corner
//!   curved more tightly than the square (`min(rx, ry)² / max(rx, ry)`
//!   under its side; 4.7·10⁻⁵). The tangent half-plane model before it
//!   was held to 0.07, and 0.35 by such a corner, and measured 0.072 and
//!   0.302 over the same shapes (the reference then 2·10⁻⁴ high, see
//!   [`Reference::coverage_with`]). The renderer's pixels add
//!   [`QUANTISATION`];
//! - plus, for a square within `δ + 1` px of a corner's arc, `δ =`
//!   [`PRECISION`]` · M`, `M` the largest magnitude among that corner's
//!   edges, radii and centre: the arc's position is only as exact as the
//!   `f32` arithmetic on those inputs, which at 1e23 px is ~1e16 px (and
//!   the `f64` reference's no better by the tangent point of an arc past
//!   ~10³² px, where `1 − s` rounds away). A square farther from every
//!   arc than that is held to [`BASE`]: a huge corner still excludes (or
//!   includes) it outright.
#![cfg(feature = "tiny-skia")]
#![allow(clippy::many_single_char_names, clippy::cast_possible_truncation)]

mod digest;
mod space;

use iced::advanced::Renderer as _;
use iced::advanced::renderer::Headless as _;
use iced::{Color, Rectangle, Size};
use iced_texture_cache::iced_animate::geometry::{self, DeviceShape};
use iced_texture_cache::iced_animate::gradient::{Gradient, Side};
use iced_texture_cache::testing::headless_tiny_skia;
use iced_texture_cache::{Corners, GradientPaint, Renderer};

/// The corner model's error, as a share of a pixel.
const BASE: f64 = 1e-4;
/// What 8-bit quantisation adds to the renderer's pixels: half a step.
const QUANTISATION: f64 = 0.5 / 255.0;
/// The relative precision of an arc's position: 2⁻¹⁹ (32 `f32` ulps).
const PRECISION: f64 = 1.0 / 524_288.0;
/// The viewport the renderer cases draw into, in pixels a side.
const VIEW: u32 = 16;

/// xorshift64*: deterministic, dependency-free.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1_u64 << 53) as f64
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    /// A length over the whole positive `f32` range: log-uniform from the
    /// smallest subnormal to `f32::MAX`, with the ends and zero weighted in.
    fn length(&mut self) -> f32 {
        match self.below(12) {
            0 => 0.0,
            1 => f32::MAX,
            2 => f32::from_bits(1 + self.below(1 << 23) as u32), // subnormal
            3 => (self.unit() * 64.0) as f32,                    // UI-sized
            _ => {
                let exponent = -149.0 + self.unit() * (128.0 + 149.0);
                let v = 2_f64.powf(exponent).min(f64::from(f32::MAX));
                v as f32
            }
        }
    }

    /// A shape's side: never zero (an empty shape draws nothing).
    fn side(&mut self) -> f32 {
        match self.below(6) {
            0 => f32::MAX,
            1 => (1.0 + self.unit() * 64.0) as f32,
            _ => {
                let exponent = -20.0 + self.unit() * 148.0;
                (2_f64.powf(exponent).min(f64::from(f32::MAX))) as f32
            }
        }
    }
}

/// One rounded rectangle: `rect` `[left, top, right, bottom]` as `f32`
/// edges, its logical `width` and `height` (what radii normalise
/// against), and its requested radii.
#[derive(Debug, Clone, Copy)]
struct Case {
    x: f32,
    y: f32,
    width: f32,
    height: f32,
    radii: [[f32; 2]; 4],
}

impl Case {
    fn edges(&self) -> [f32; 4] {
        [self.x, self.y, self.x + self.width, self.y + self.height]
    }

    /// A random UI-sized shape (1–40 px a side, elliptic radii up to
    /// 30 px, each corner its own), placed so its corners show.
    fn ui(rng: &mut Rng) -> Self {
        let mut length = |lo: f64, hi: f64| (lo + rng.unit() * (hi - lo)) as f32;
        let (width, height) = (length(1.0, 40.0), length(1.0, 40.0));
        let radii = [(); 4].map(|()| [length(0.0, 30.0), length(0.0, 30.0)]);
        let (x, y) = (length(-20.0, 12.0), length(-20.0, 12.0));
        Self {
            x,
            y,
            width,
            height,
            radii,
        }
    }

    /// A random shape with one of its corners near the viewport.
    fn random(rng: &mut Rng) -> Self {
        let (width, height) = (rng.side(), rng.side());
        let mut radii = [[0.0; 2]; 4];
        match rng.below(4) {
            // Circular, equal.
            0 => radii = [[rng.length(); 2]; 4],
            // Elliptic, equal.
            1 => radii = [[rng.length(), rng.length()]; 4],
            // Every corner and axis its own.
            _ => {
                for r in &mut radii {
                    *r = [rng.length(), rng.length()];
                }
            }
        }
        // The corner (or a side's middle) placed in or around the viewport.
        let at = |rng: &mut Rng| (-4.0 + rng.unit() * (f64::from(VIEW) + 8.0)) as f32;
        let (u, v) = (at(rng), at(rng));
        let (x, y) = match rng.below(5) {
            0 => (u, v),
            1 => (u - width, v),
            2 => (u - width, v - height),
            3 => (u, v - height),
            _ => (u - width / 2.0, v - height / 2.0),
        };
        Self {
            x,
            y,
            width,
            height,
            radii,
        }
    }
}

/// CSS Backgrounds 3 "Overlapping Curves", in `f64`: NaN, negative and
/// `−∞` radii are zero (as the renderer takes them), and `+∞` is a
/// radius of 10³⁰⁰ — huge beside any `f32` — so that it is scaled as CSS
/// scales a huge radius, to the largest that fits.
fn normalise(width: f64, height: f64, radii: [[f32; 2]; 4]) -> [[f64; 2]; 4] {
    let r = radii.map(|r| {
        r.map(|v| {
            if v == f32::INFINITY {
                1e300
            } else if v.is_finite() {
                f64::from(v.max(0.0))
            } else {
                0.0
            }
        })
    });
    let [tl, tr, br, bl] = r;
    let ratio = |l: f64, s: f64| if s > 0.0 { l / s } else { f64::INFINITY };
    let f = ratio(width, tl[0] + tr[0])
        .min(ratio(width, bl[0] + br[0]))
        .min(ratio(height, tl[1] + bl[1]))
        .min(ratio(height, tr[1] + br[1]))
        .min(1.0);
    r.map(|r| r.map(|v| v * f))
}

/// How far in from a side the arc of radii `(along, across)` is at
/// `s = distance from the corner's centre line / across`, `0..=1`.
fn cut(along: f64, s: f64) -> f64 {
    let s = s.clamp(0.0, 1.0);
    along * s * s / (1.0 + (1.0 - s * s).sqrt())
}

/// Midpoint-rule samples per piece of the reference's integral.
const N: usize = 192;

/// The rounded rectangle in `f64`.
struct Reference {
    edges: [f64; 4],
    radii: [[f64; 2]; 4],
}

impl Reference {
    fn new(edges: [f32; 4], radii: [[f64; 2]; 4]) -> Self {
        Self {
            edges: edges.map(f64::from),
            radii,
        }
    }

    /// The shape's horizontal extent at height `y`.
    fn span(&self, y: f64) -> (f64, f64) {
        let [l, t, r, b] = self.edges;
        let [tl, tr, br, bl] = self.radii;
        let band = |radius: [f64; 2], top: bool| {
            let [rx, ry] = radius;
            if rx <= 0.0 || ry <= 0.0 {
                return 0.0;
            }
            let from = if top { t + ry - y } else { y - (b - ry) };
            if from <= 0.0 { 0.0 } else { cut(rx, from / ry) }
        };
        (
            l + band(tl, true).max(band(bl, false)),
            r - band(tr, true).max(band(br, false)),
        )
    }

    /// The heights where the arcs cross `x`, and the bands' ends.
    fn breaks(&self, x: [f64; 2], out: &mut Vec<f64>) {
        let [l, t, r, b] = self.edges;
        out.extend([t, b]);
        for (i, [rx, ry]) in self.radii.into_iter().enumerate() {
            if rx <= 0.0 || ry <= 0.0 {
                continue;
            }
            let top = i < 2;
            let left = i == 0 || i == 3;
            out.push(if top { t + ry } else { b - ry });
            for x in x {
                let c = if left { (x - l) / rx } else { (r - x) / rx };
                if (0.0..=1.0).contains(&c) {
                    let s = (c * (2.0 - c)).sqrt();
                    out.push(if top {
                        t + ry - ry * s
                    } else {
                        b - ry + ry * s
                    });
                }
            }
        }
    }

    /// The area of `[x0, x1] × [y0, y1]` inside, over the square's area.
    fn coverage(&self, square: [f64; 4]) -> f64 {
        self.coverage_with(square, N)
    }

    /// [`coverage`](Self::coverage) with `n` samples a piece.
    fn coverage_with(&self, square: [f64; 4], n: usize) -> f64 {
        let [x0, y0, x1, y1] = square;
        let [_, t, _, b] = self.edges;
        let (lo, hi) = (y0.max(t), y1.min(b));
        if hi <= lo {
            return 0.0;
        }
        let mut cuts = vec![lo, hi];
        self.breaks([x0, x1], &mut cuts);
        cuts.retain(|c| c.is_finite() && *c >= lo && *c <= hi);
        cuts.sort_by(f64::total_cmp);
        cuts.dedup();
        let width = |y: f64| {
            let (a, b) = self.span(y);
            (b.min(x1) - a.max(x0)).max(0.0)
        };
        let mut area = 0.0;
        for piece in cuts.windows(2) {
            let (a, c) = (piece[0], piece[1]);
            if c <= a {
                continue;
            }
            // Smoothstep substitution: the arcs' square-root ends at a band's
            // edge become smooth; then the midpoint rule, its weights
            // normalised to sum to 1 (as sampled, `6u(1 − u)` sums to
            // `1 + 1/(2n²)`: a straight edge's coverage was 2·10⁻⁴ high).
            let (mut sum, mut weights) = (0.0, 0.0);
            for k in 0..n {
                let u = (k as f64 + 0.5) / n as f64;
                let y = a + (c - a) * u * u * (3.0 - 2.0 * u);
                let weight = 6.0 * u * (1.0 - u);
                sum += width(y) * weight;
                weights += weight;
            }
            area += sum / weights * (c - a);
        }
        area / ((x1 - x0) * (y1 - y0))
    }

    /// The tolerance for `square` (see the module) and the class it is
    /// in, for the measurement: by a sharp corner or not, with precision
    /// slack or not.
    fn classify(&self, square: [f64; 4]) -> (f64, Class) {
        let [l, t, r, b] = self.edges;
        let [x0, y0, x1, y1] = square;
        let (px, py) = (x0.midpoint(x1), y0.midpoint(y1));
        let reach = (x1 - x0).max(y1 - y0);
        let mut slack: f64 = 0.0;
        let mut sharp = false;
        for (i, [rx, ry]) in self.radii.into_iter().enumerate() {
            if rx <= 0.0 || ry <= 0.0 {
                continue;
            }
            let left = i == 0 || i == 3;
            let top = i < 2;
            let (ex, ey) = (if left { l } else { r }, if top { t } else { b });
            let (cx, cy) = (
                if left { l + rx } else { r - rx },
                if top { t + ry } else { b - ry },
            );
            let m = [
                ex.abs(),
                ey.abs(),
                rx,
                ry,
                cx.abs(),
                cy.abs(),
                px.abs(),
                py.abs(),
            ]
            .into_iter()
            .fold(0.0, f64::max);
            let delta = PRECISION * m;
            let margin = delta + reach;
            // Outside the corner's box (grown by the margin): its arc is
            // farther than that.
            let (bx0, bx1) = if left { (l, l + rx) } else { (r - rx, r) };
            let (by0, by1) = if top { (t, t + ry) } else { (b - ry, b) };
            if x1 < bx0 - margin || x0 > bx1 + margin || y1 < by0 - margin || y0 > by1 + margin {
                continue;
            }
            if rx.min(ry) * rx.min(ry) < rx.max(ry) * reach {
                sharp = true;
            }
            // Within the quadrant: the level sets of the normalised radius
            // `ρ` are the ellipse scaled about its centre, so the arc is at
            // least `|ρ − 1| · min(rx, ry)` away.
            let (ox, oy) = (
                if left { cx - px } else { px - cx },
                if top { cy - py } else { py - cy },
            );
            if ox >= 0.0 && oy >= 0.0 {
                let rho = (ox / rx).hypot(oy / ry);
                if (rho - 1.0).abs() * rx.min(ry) > margin {
                    continue;
                }
            }
            slack = slack.max(delta);
        }
        // Slack under 10⁻³ (magnitudes under ~500 px) is negligible.
        let class = match (sharp, slack >= 1e-3) {
            (false, false) => Class::Base,
            (true, false) => Class::Sharp,
            (false, true) => Class::BaseSlack,
            (true, true) => Class::SharpSlack,
        };
        (BASE + slack.min(1.0), class)
    }
}

/// Where a square is, for the measurement: by a corner curved more
/// tightly than the square or not, each with or without a precision slack
/// (of 10⁻³ or more) near a huge corner's arc.
#[derive(Debug, Clone, Copy)]
enum Class {
    Base,
    Sharp,
    BaseSlack,
    SharpSlack,
}

/// The renderer's view of `case`: its edges, its radii normalised in `f32`
/// against the logical size, as `GradientPaint::device` does at 1×.
fn device(case: &Case) -> DeviceShape {
    DeviceShape {
        rect: case.edges(),
        radii: geometry::normalise_radii(case.width, case.height, case.radii),
    }
}

fn reference(case: &Case) -> Reference {
    Reference::new(
        case.edges(),
        normalise(f64::from(case.width), f64::from(case.height), case.radii),
    )
}

/// The fixed cases, `count` over the whole range and `count` UI-sized.
fn cases(seed: u64, count: usize) -> Vec<Case> {
    let mut rng = Rng(seed);
    let mut cases = vec![
        // Finding 5: radii that overflow when summed.
        Case {
            x: 0.0,
            y: 0.0,
            width: 100.0,
            height: 100.0,
            radii: [[f32::MAX; 2]; 4],
        },
        // Finding 6: a circle of radius 1e23.
        Case {
            x: 0.0,
            y: 0.0,
            width: 2e23,
            height: 2e23,
            radii: [[1e23; 2]; 4],
        },
        // The largest shape and radii.
        Case {
            x: 0.0,
            y: 0.0,
            width: f32::MAX,
            height: f32::MAX,
            radii: [[f32::MAX; 2]; 4],
        },
        // Unequal, overflowing per corner.
        Case {
            x: 1.0,
            y: 2.0,
            width: 13.0,
            height: 11.0,
            radii: [
                [f32::MAX, 1.0],
                [3.0, f32::MAX],
                [1e-30, 1e30],
                [f32::MIN_POSITIVE, 7.0],
            ],
        },
        // Round 7: infinite radii, a capsule (they were square)...
        Case {
            x: 1.0,
            y: 2.0,
            width: 13.0,
            height: 9.0,
            radii: [[f32::INFINITY; 2]; 4],
        },
        // ...one corner the largest circle that fits beside finite ones...
        Case {
            x: 1.5,
            y: 0.25,
            width: 14.0,
            height: 10.0,
            radii: [[f32::INFINITY; 2], [3.0; 2], [2.0, 5.0], [4.0; 2]],
        },
        // ...and infinite on one axis, beside NaN and −∞.
        Case {
            x: 0.75,
            y: 1.25,
            width: 12.0,
            height: 13.0,
            radii: [
                [f32::INFINITY, 6.0],
                [f32::INFINITY, f32::INFINITY],
                [f32::NAN, 2.0],
                [f32::NEG_INFINITY, f32::INFINITY],
            ],
        },
    ];
    cases.extend((0..count).map(|_| Case::random(&mut rng)));
    cases.extend((0..count).map(|_| Case::ui(&mut rng)));
    // Round 7: random shapes with infinite radii (their own seed, so the
    // cases above are as they were).
    let mut rng = Rng(seed ^ 0x1f1f_1f1f);
    cases.extend((0..count / 10).map(|_| {
        let mut case = if rng.below(2) == 0 {
            Case::ui(&mut rng)
        } else {
            Case::random(&mut rng)
        };
        for v in case.radii.iter_mut().flatten() {
            if rng.below(3) == 0 {
                *v = f32::INFINITY;
            }
        }
        case
    }));
    cases
}

/// `default` random cases of each kind, or `CORNER_COVERAGE_CASES` (for
/// a longer measurement).
fn count(default: usize) -> usize {
    std::env::var("CORNER_COVERAGE_CASES")
        .ok()
        .and_then(|n| n.parse().ok())
        .unwrap_or(default)
}

/// The reference's own error, against itself at ten times the samples:
/// under 10⁻⁵ of a square (so well under the tolerances it checks).
#[test]
fn the_reference_converges() {
    let mut worst: f64 = 0.0;
    for case in cases(0x5eed_c0de_0003, 50) {
        let exact = reference(&case);
        for size in [1.0, 0.25] {
            for j in 0..(3.0 / size) as u32 {
                for i in 0..(3.0 / size) as u32 {
                    // Around the shape's top-left and bottom-right corners.
                    for (ox, oy) in [
                        (case.x, case.y),
                        (case.x + case.width, case.y + case.height),
                    ] {
                        let x0 = f64::from(ox) - 1.5 + f64::from(i) * size;
                        let y0 = f64::from(oy) - 1.5 + f64::from(j) * size;
                        let square = [x0, y0, x0 + size, y0 + size];
                        let d =
                            (exact.coverage(square) - exact.coverage_with(square, 10 * N)).abs();
                        if d.is_finite() {
                            worst = worst.max(d);
                        }
                    }
                }
            }
        }
    }
    eprintln!("reference error {worst}");
    assert!(worst < 1e-5, "{worst}");
}

/// The worst excess over the tolerance, with where.
#[derive(Debug, Default)]
struct Worst {
    excess: f64,
    error: f64,
    what: String,
    /// Where the largest error was, whatever its tolerance.
    largest: String,
    /// The worst error per [`Class`], in its order.
    by_class: [f64; 4],
}

impl Worst {
    fn note(
        &mut self,
        got: f64,
        want: f64,
        (tolerance, class): (f64, Class),
        what: impl Fn() -> String,
    ) {
        let error = (got - want).abs();
        if error > self.error {
            self.largest = format!("{} (±{tolerance})", what());
        }
        self.error = self.error.max(error);
        let k = class as usize;
        self.by_class[k] = self.by_class[k].max(error);
        if error - tolerance > self.excess || (!got.is_finite() && self.excess.is_finite()) {
            self.excess = if got.is_finite() {
                error - tolerance
            } else {
                f64::INFINITY
            };
            self.what = what();
        }
    }
}

/// Every square of sides `1`, `1/4` and `1/32` (the renderer's pixel and
/// sub-pixels) centred on the viewport's grid, through `paint::coverage`,
/// against the reference.
#[test]
fn coverage_matches_the_f64_reference_over_the_f32_range() {
    let mut worst = Worst::default();
    for case in cases(0x5eed_c0de_0001, count(400)) {
        let shape = device(&case);
        let exact = reference(&case);
        for size in [1.0_f32, 0.25, 1.0 / 32.0] {
            let n = (VIEW as f32 / size) as u32;
            // Every pixel, and a strided sample of the finer grids.
            let step = if size == 1.0 { 1 } else { 7 };
            for j in (0..n).step_by(step) {
                for i in (0..n).step_by(step) {
                    let p = [(i as f32 + 0.5) * size, (j as f32 + 0.5) * size];
                    let h = 0.5 * f64::from(size);
                    let square = [
                        f64::from(p[0]) - h,
                        f64::from(p[1]) - h,
                        f64::from(p[0]) + h,
                        f64::from(p[1]) + h,
                    ];
                    let got = f64::from(geometry::coverage(&shape, p, size));
                    let want = exact.coverage(square);
                    let tolerance = exact.classify(square);
                    worst.note(got, want, tolerance, || {
                        format!("{case:?} at {p:?} size {size}: {got} vs {want} (±{tolerance:?})")
                    });
                }
            }
        }
    }
    eprintln!("worst error {}; {worst:?}", worst.error);
    assert!(worst.excess <= 0.0, "{worst:?}");
}

/// A solid white gradient filling `case`'s shape, its box the viewport
/// (so only the shape's own edges show), drawn directly at 1× and read
/// back over black.
fn draw(renderer: &mut Renderer, case: &Case) -> Vec<u8> {
    use iced_texture_cache::GradientRenderer as _;
    let view = Size::new(VIEW as f32, VIEW as f32);
    let white = Gradient::linear(Side::Right)
        .stop(Color::WHITE)
        .stop(Color::WHITE);
    let gradient_box = Rectangle::new(iced::Point::new(-2.0, -2.0), Size::new(20.0, 20.0));
    let resolved = std::sync::Arc::new(
        white
            .resolve_for(gradient_box.size(), renderer.gradient_encoding())
            .expect("valid"),
    );
    let [tl, tr, br, bl] = case.radii.map(|[x, y]| iced::Vector::new(x, y));
    let paint = GradientPaint::new(
        resolved,
        Rectangle::new(
            iced::Point::new(case.x, case.y),
            Size::new(case.width, case.height),
        ),
    )
    .with_gradient_box(gradient_box)
    .with_corners(Corners {
        top_left: tl,
        top_right: tr,
        bottom_right: br,
        bottom_left: bl,
    })
    .with_dither(false);
    let cache = iced_texture_cache::GradientCache::default();
    let mut shot = Vec::new();
    // Twice: a screenshot sets the scale factor the next draw is at.
    for _ in 0..2 {
        renderer.reset(Rectangle::with_size(view));
        renderer.draw_gradient(&paint, &cache);
        shot = digest::note(renderer.screenshot(iced::Size::new(VIEW, VIEW), 1.0, Color::BLACK));
    }
    shot
}

/// The alpha bytes a coverage within `tolerance` of `want`, rounded to
/// nearest, may store.
#[cfg(feature = "wgpu")]
fn alpha_bytes(want: f64, tolerance: f64) -> std::ops::RangeInclusive<u8> {
    let lo = (255.0 * (want - tolerance) - 0.5).ceil().clamp(0.0, 255.0);
    let hi = (255.0 * (want + tolerance) + 0.5).floor().clamp(0.0, 255.0);
    lo as u8..=hi as u8
}

/// The encoded bytes a coverage within `tolerance` of `want` may store as
/// white's premultiplied colour on wgpu: `encode(c)`, rounded to nearest
/// (as the software check takes its byte).
#[cfg(feature = "wgpu")]
fn colour_bytes(want: f64, tolerance: f64) -> std::ops::RangeInclusive<u8> {
    let at = |c: f64| space::encode(c.clamp(0.0, 1.0)) * 255.0;
    let lo = (at(want - tolerance) - 0.5).ceil().clamp(0.0, 255.0);
    let hi = (at(want + tolerance) + 0.5).floor().clamp(0.0, 255.0);
    lo as u8..=hi as u8
}

/// Whether the wgpu red byte `got` of white over black is a store of a
/// coverage `c` within `tolerance` of `want`, as stored (D73 (a), D62): the
/// gradient's texel is the pair (alpha level, colour's encoded level capped
/// by it) — the alpha an 8-bit LINEAR byte `A` (`255·c` to nearest), the
/// colour `encode(c)` to nearest ([`colour_bytes`]), or that capped at
/// [`space::linear_limit`] of `A` (D85, decoded colour ≤ alpha) — composited
/// exactly over black in linear light, which stores the colour byte again.
#[cfg(feature = "wgpu")]
fn linear_holds(got: u8, want: f64, tolerance: f64) -> bool {
    let colours = colour_bytes(want, tolerance);
    colours.contains(&got)
        || alpha_bytes(want, tolerance).any(|a| {
            colours
                .clone()
                .any(|k| k.min(space::linear_limit(a)) == got)
        })
}

/// Each wgpu pixel's red byte against [`linear_holds`]; how many the
/// reference covers in part (as [`check_pixels`]); the misses, the first
/// few described, counted in `misses`.
#[cfg(feature = "wgpu")]
fn check_linear_pixels(case: &Case, pixels: &[u8], misses: &mut (usize, Vec<String>)) -> usize {
    let exact = reference(case);
    let mut partial = 0;
    for j in 0..VIEW {
        for i in 0..VIEW {
            let square = [
                f64::from(i),
                f64::from(j),
                f64::from(i + 1),
                f64::from(j + 1),
            ];
            let got = pixels[((j * VIEW + i) * 4) as usize];
            let want = exact.coverage(square);
            let (tolerance, _) = exact.classify(square);
            partial += usize::from(want > 0.01 && want < 0.99 && tolerance < 0.5);
            if !linear_holds(got, want, tolerance) {
                misses.0 += 1;
                if misses.1.len() < 6 {
                    let (alphas, colours) =
                        (alpha_bytes(want, tolerance), colour_bytes(want, tolerance));
                    misses.1.push(format!(
                        "{case:?} at pixel ({i}, {j}): {got} for coverage {want} (±{tolerance}, \
                         alpha bytes {alphas:?}, colour bytes {colours:?})"
                    ));
                }
            }
        }
    }
    partial
}

/// Each pixel's red byte of `pixels` (white over black: its coverage)
/// against the reference; how many the reference covers in part, within
/// [`BASE`]'s tolerance (so that the cases are seen to test edges and
/// corners, not only empty and full pixels).
fn check_pixels(case: &Case, pixels: &[u8], worst: &mut Worst, backend: &str) -> usize {
    let exact = reference(case);
    let mut partial = 0;
    for j in 0..VIEW {
        for i in 0..VIEW {
            let square = [
                f64::from(i),
                f64::from(j),
                f64::from(i + 1),
                f64::from(j + 1),
            ];
            let got = f64::from(pixels[((j * VIEW + i) * 4) as usize]) / 255.0;
            let want = exact.coverage(square);
            let (tolerance, class) = exact.classify(square);
            let tolerance = (tolerance + QUANTISATION, class);
            partial += usize::from(want > 0.01 && want < 0.99 && tolerance.0 < 0.5);
            worst.note(got, want, tolerance, || {
                format!("{backend} {case:?} at pixel ({i}, {j}): {got} vs {want} (±{tolerance:?})")
            });
        }
    }
    partial
}

/// Findings 5 and 6 through the public software renderer.
#[test]
fn overflowing_and_underflowing_corners_exclude_their_corner_pixels() {
    let mut renderer = headless_tiny_skia();
    for case in &cases(1, 0)[..3] {
        let pixels = draw(&mut renderer, case);
        // White over black: red is the coverage.
        assert_eq!(
            pixels[0], 0,
            "{case:?}: the top-left pixel is outside the arc"
        );
    }
}

/// The renderer's pixels against the reference: the software backend.
#[test]
fn the_software_renderer_matches_the_f64_reference() {
    let mut renderer = headless_tiny_skia();
    let mut worst = Worst::default();
    let mut partial = 0;
    for case in cases(0x5eed_c0de_0002, count(300)) {
        let pixels = draw(&mut renderer, &case);
        partial += check_pixels(&case, &pixels, &mut worst, "cpu");
    }
    eprintln!(
        "worst error {}; {partial} partial pixels; {worst:?}",
        worst.error
    );
    assert!(worst.excess <= 0.0, "{worst:?}");
    assert!(partial > 1000, "{partial} partial pixels");
}

/// A solid red 4×4 px texture composited at (2, 2) over white with
/// circular corners of `radius`, as an 8×8 screenshot.
fn composite_corners(renderer: &mut Renderer, radius: f32) -> Vec<u8> {
    use iced::advanced::renderer::Quad;
    use iced_texture_cache::{Composite, FilterQuality, TextureCache, TextureRenderer as _};
    let canvas = Rectangle::with_size(Size::new(8.0, 8.0));
    let cache = TextureCache::new();
    let _ = renderer.record(&cache, Size::new(4, 4), 1.0, |r| {
        r.fill_quad(
            Quad {
                bounds: Rectangle::with_size(Size::new(4.0, 4.0)),
                ..Quad::default()
            },
            Color::from_rgb(1.0, 0.0, 0.0),
        );
    });
    renderer.reset(canvas);
    let bounds = Rectangle::new(iced::Point::new(2.0, 2.0), Size::new(4.0, 4.0));
    renderer.draw_cached(
        &cache,
        bounds,
        bounds,
        canvas,
        Composite::new(FilterQuality::Bilinear).corners(iced::border::Radius::from(radius)),
    );
    digest::note(renderer.screenshot(iced::Size::new(8, 8), 1.0, Color::WHITE))
}

/// Round 7: a composite's infinite corner radius is the largest that
/// fits (a 4 px square's 2 px circle), as CSS takes a huge radius; it
/// was NaN after clamping, and the corners square.
fn assert_an_infinite_composite_radius_is_a_circle(renderer: &mut Renderer) {
    let infinite = composite_corners(renderer, f32::INFINITY);
    let circle = composite_corners(renderer, 2.0);
    let square = composite_corners(renderer, 0.0);
    assert_ne!(circle, square, "the 2 px circle cuts the corners");
    assert_eq!(infinite, circle);
}

#[test]
fn an_infinite_composite_radius_is_the_largest_that_fits() {
    assert_an_infinite_composite_radius_is_a_circle(&mut headless_tiny_skia());
}

#[cfg(feature = "wgpu")]
mod gpu {
    use super::*;
    use iced::advanced::renderer::Headless;

    fn headless_wgpu() -> Renderer {
        iced_test::futures::futures::executor::block_on(<Renderer as Headless>::new(
            iced::Font::DEFAULT,
            iced::Pixels(16.0),
            Some("wgpu"),
        ))
        .expect("a GPU adapter is available")
    }

    /// Findings 5 and 6 through the public GPU renderer.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn overflowing_and_underflowing_corners_exclude_their_corner_pixels_on_the_gpu() {
        let mut renderer = headless_wgpu();
        for case in &cases(1, 0)[..3] {
            let pixels = draw(&mut renderer, case);
            assert_eq!(
                pixels[0], 0,
                "{case:?}: the top-left pixel is outside the arc"
            );
        }
    }

    /// Round 7: a composite's infinite radius, on the GPU.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn an_infinite_composite_radius_is_the_largest_that_fits_on_the_gpu() {
        assert_an_infinite_composite_radius_is_a_circle(&mut headless_wgpu());
    }

    /// The GPU's pixels against the reference, as stored in its own space
    /// ([`linear_holds`], D62 and D73 (a)). Until takeover 38 they were
    /// read as encoded coverage (`byte / 255`, the software backend's
    /// space) and compared with the software backend's pixels within one
    /// level: wgpu stores white over black at coverage `c` as
    /// `encode(c)`, up to 73 levels from `255 · c`.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn the_gpu_renderer_matches_the_f64_reference_as_stored() {
        let mut gpu_renderer = headless_wgpu();
        let mut misses = (0, Vec::new());
        let mut partial = 0;
        for case in cases(0x5eed_c0de_0002, count(300)) {
            let gpu = draw(&mut gpu_renderer, &case);
            partial += check_linear_pixels(&case, &gpu, &mut misses);
        }
        eprintln!("{partial} partial pixels; {} misses", misses.0);
        assert!(misses.0 == 0, "{} pixels, first {:?}", misses.0, misses.1);
        assert!(partial > 1000, "{partial} partial pixels");
    }
}
