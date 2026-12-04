//! An independent `f64` reference for a pane of glass over a named source
//! (`draw_frosted`), in either backend's blending space (D62): the source's
//! blurred derivative as each backend STORES it, read bilinearly under a
//! map, cut by the derivative's own edge and by the pane, drawn over a white
//! page.
//!
//! Typed from the documented contracts, sharing no code with the renderer:
//! - the derivative (`docs/design/filter.md` "Glass on the shared kernel",
//!   D13): the source filtered whole, at its own resolution, over its
//!   extent grown by the chain's reach; its values are the filter's working
//!   values (premultiplied ENCODED, `effect/boundary.rs`'s definitions,
//!   D64), each within the plan's error bound of the exact chain
//!   (`Plan::error_bound`, under half a step), then stored as the software
//!   backend stores them: `P = round(255·p)`, either 8-bit value around the
//!   exact one ([`super::stored`]);
//! - wgpu then carries the stored working bytes into its sRGB cache (D64's
//!   store, typed again here as [`carried`]) and reads them decoded in
//!   linear light; tiny-skia keeps the working bytes;
//! - the read: the derivative's texel grid spans its extent, read by the
//!   bilinear kernel clamped to texel centres (`space::resample`), held to
//!   a premultiplied colour, its quad's edges ramping one device pixel wide,
//!   times the pane's rounded coverage ([`super::resample::rounded_coverage`]),
//!   drawn over white as [`super::resample::over_white`] draws it.
//!
//! What is an interval: each derivative texel is a store of an exact value,
//! so it may hold either byte around it; a pixel's expected bytes are what
//! every such choice can give (each sum is monotone in each texel's value,
//! so the extremes are taken texel by texel), then the backend's own stores
//! of the pixel, as `over_white` enumerates them.
#![allow(
    dead_code,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::many_single_char_names
)]

use super::resample::{H, Rect, apply, jacobian, rounded_coverage};
use super::{Space, decode, encode, linear_limit, stored};

/// D64's store into a wgpu cache, typed from its definition: the wgpu cache
/// byte of a stored working (encoded premultiplied) colour byte `p` at alpha
/// byte `a`: un-premultiplied in encoded values (`min(P/A, 1)`), decoded,
/// premultiplied in linear light, encoded and rounded to nearest, half up,
/// held at the largest byte whose decode is at most the alpha (D85,
/// [`linear_limit`]); no colour at `A = 0`.
pub(crate) fn carried(p: u8, a: u8) -> u8 {
    if a == 0 {
        return 0;
    }
    let alpha = f64::from(a) / 255.0;
    let straight = (f64::from(p) / f64::from(a)).min(1.0);
    let steps = 255.0 * encode(decode(straight) * alpha);
    ((steps + 0.5).floor().clamp(0.0, 255.0) as u8).min(linear_limit(a))
}

/// D64's load from a wgpu cache, typed from its definition (the filter's
/// working byte of a cache texel `(b, a)`): no colour at `A = 0`; the D85
/// cap byte and past it, white (`P = A`); else un-premultiplied in linear
/// light (`min(decode(b)/α, 1)`), encoded, premultiplied in encoded values
/// and rounded to nearest, half up.
pub(crate) fn working(b: u8, a: u8) -> u8 {
    if a == 0 {
        return 0;
    }
    if b >= linear_limit(a) {
        return a;
    }
    let alpha = f64::from(a) / 255.0;
    let straight = (decode(f64::from(b) / 255.0) / alpha).min(1.0);
    (255.0 * encode(straight) * alpha + 0.5)
        .floor()
        .clamp(0.0, 255.0) as u8
}

/// One derivative texel, as the stores may leave it: per colour channel the
/// least and most of what it adds to a pixel per unit of weight.
#[derive(Clone, Copy, Debug)]
struct Texel {
    /// wgpu: `decode(b) − A/255` (colour minus alpha in linear light, what
    /// the texel adds to `1 −` over white), least and most per channel.
    linear: [(f64, f64); 3],
    /// tiny-skia: the stored working colour `P/255`, least and most.
    colour: [(f64, f64); 3],
    /// The stored alpha `A/255`, least and most.
    alpha: (f64, f64),
}

impl Texel {
    /// The texel holding a store of `exact` (working values in steps,
    /// premultiplied encoded RGBA).
    fn of(exact: [f64; 4]) -> Self {
        Self::between(exact, exact)
    }

    /// The texel holding a store of any value from `lo` to `hi` (per
    /// channel, working values in steps, premultiplied encoded RGBA).
    fn between(lo: [f64; 4], hi: [f64; 4]) -> Self {
        let (a0, a1) = (stored(lo[3]).0, stored(hi[3]).1);
        let mut linear = [(f64::INFINITY, f64::NEG_INFINITY); 3];
        let mut colour = [(0.0, 0.0); 3];
        for c in 0..3 {
            let (p0, p1) = (stored(lo[c]).0, stored(hi[c]).1);
            colour[c] = (f64::from(p0) / 255.0, f64::from(p1) / 255.0);
            for p in p0..=p1 {
                for a in a0..=a1 {
                    let v = decode(f64::from(carried(p, a)) / 255.0) - f64::from(a) / 255.0;
                    linear[c] = (linear[c].0.min(v), linear[c].1.max(v));
                }
            }
        }
        Self {
            linear,
            colour,
            alpha: (f64::from(a0) / 255.0, f64::from(a1) / 255.0),
        }
    }
}

/// A source's blurred derivative over its extent.
#[derive(Clone, Debug)]
pub(crate) struct Derivative {
    /// The extent, in the source's texels: `[x0, y0, x1, y1)`.
    extent: [i64; 4],
    texels: Vec<Texel>,
}

impl Derivative {
    /// The derivative over `extent` (source texels, `[x0, y0, x1, y1)`)
    /// whose texel `(x, y)` holds a store of `exact(x, y)`: working values in
    /// steps, premultiplied encoded RGBA.
    pub(crate) fn new(extent: [i64; 4], exact: impl Fn(i64, i64) -> [f64; 4]) -> Self {
        let [x0, y0, x1, y1] = extent;
        let mut texels = Vec::new();
        for y in y0..y1 {
            for x in x0..x1 {
                texels.push(Texel::of(exact(x, y)));
            }
        }
        Self { extent, texels }
    }

    /// The derivative over `extent` whose texel `(x, y)` holds a store of a
    /// value between the two of `range(x, y)` (each channel): for a
    /// derivative whose exact values are themselves known only as far as
    /// earlier stores allow.
    pub(crate) fn between(
        extent: [i64; 4],
        range: impl Fn(i64, i64) -> ([f64; 4], [f64; 4]),
    ) -> Self {
        let [x0, y0, x1, y1] = extent;
        let mut texels = Vec::new();
        for y in y0..y1 {
            for x in x0..x1 {
                let (lo, hi) = range(x, y);
                texels.push(Texel::between(lo, hi));
            }
        }
        Self { extent, texels }
    }

    fn width(&self) -> i64 {
        self.extent[2] - self.extent[0]
    }

    fn height(&self) -> i64 {
        self.extent[3] - self.extent[1]
    }

    /// The bilinear taps at `(x, y)` (source texels, centres at half
    /// integers), clamped to the extent's texel centres: indices and weights.
    fn taps(&self, x: f64, y: f64) -> [(usize, f64); 4] {
        let (w, h) = (self.width() as f64, self.height() as f64);
        let x = (x - self.extent[0] as f64).clamp(0.5, (w - 0.5).max(0.5)) - 0.5;
        let y = (y - self.extent[1] as f64).clamp(0.5, (h - 0.5).max(0.5)) - 0.5;
        let (fx, fy) = (x - x.floor(), y - y.floor());
        let (tx, ty) = (x.floor() as i64, y.floor() as i64);
        let at = |dx: i64, dy: i64| {
            let cx = (tx + dx).min(self.width() - 1);
            let cy = (ty + dy).min(self.height() - 1);
            (cy * self.width() + cx) as usize
        };
        [
            (at(0, 0), (1.0 - fx) * (1.0 - fy)),
            (at(1, 0), fx * (1.0 - fy)),
            (at(0, 1), (1.0 - fx) * fy),
            (at(1, 1), fx * fy),
        ]
    }

    /// What a backend storing in `space` may show, per channel, where the
    /// derivative is read at `(x, y)` (source texels) at `coverage`, over
    /// white.
    pub(crate) fn over_white(&self, space: Space, x: f64, y: f64, coverage: f64) -> [(u8, u8); 3] {
        if coverage <= 0.0 {
            return [(255, 255); 3];
        }
        let taps = self.taps(x, y);
        let sum = |f: &dyn Fn(&Texel) -> f64| -> f64 {
            taps.iter()
                .filter(|(_, w)| *w != 0.0)
                .map(|&(i, w)| w * f(&self.texels[i]))
                .sum()
        };
        std::array::from_fn(|c| match space {
            Space::Linear => {
                // `c·k + 1 − a·k`, the colour held to `[0, a]`: at most 1.
                let lo = (1.0 + coverage * sum(&|t| t.linear[c].0)).clamp(0.0, 1.0);
                let hi = (1.0 + coverage * sum(&|t| t.linear[c].1)).clamp(0.0, 1.0);
                (stored(encode(lo) * 255.0).0, stored(encode(hi) * 255.0).1)
            }
            Space::Encoded => {
                let (s0, s1) = (sum(&|t| t.colour[c].0), sum(&|t| t.colour[c].1));
                let (a0, a1) = (sum(&|t| t.alpha.0), sum(&|t| t.alpha.1));
                encoded_over_white((s0, s1), (a0, a1), coverage)
            }
        })
    }
}

/// tiny-skia's draw of a sample over white (`resample::write_straight`: the
/// straight colour and the alpha each stored, then premultiplied, stored,
/// and drawn source-over, `P + 255 − A`), for a premultiplied colour within
/// `colour` and an alpha within `alpha` at `coverage`: the least and most
/// byte any of those values and stores can give.
fn encoded_over_white(colour: (f64, f64), alpha: (f64, f64), coverage: f64) -> (u8, u8) {
    let (a_lo, a_hi) = (alpha.0 * coverage * 255.0, alpha.1 * coverage * 255.0);
    if a_hi <= 0.0 {
        return (255, 255);
    }
    let straight_lo = if alpha.1 > 0.0 {
        (colour.0 / alpha.1 * 255.0).min(255.0)
    } else {
        0.0
    };
    let straight_hi = if alpha.0 > 0.0 {
        (colour.1 / alpha.0 * 255.0).min(255.0)
    } else {
        255.0
    };
    let (mut lo, mut hi) = (u8::MAX, u8::MIN);
    for s in stored(straight_lo).0..=stored(straight_hi).1 {
        for a in stored(a_lo).0..=stored(a_hi).1 {
            let (p0, p1) = stored(f64::from(s) * f64::from(a) / 255.0);
            for p in [p0, p1] {
                let out = (u16::from(p) + 255 - u16::from(a)).min(255) as u8;
                lo = lo.min(out);
                hi = hi.max(out);
            }
        }
    }
    (lo, hi)
}

/// A pane of glass: `to_source` maps device pixels to the source's texels,
/// the derivative's quad is its extent there, the pane's rounded shape
/// `pane` (device pixels; the pane is not transformed) with `radii`.
#[derive(Clone, Debug)]
pub(crate) struct Glass {
    pub(crate) derivative: Derivative,
    pub(crate) to_source: H,
    pub(crate) pane: Rect,
    pub(crate) radii: [f64; 4],
}

impl Glass {
    /// The bytes a backend in `space` may show at device pixel `(px, py)`.
    pub(crate) fn at(&self, space: Space, px: u32, py: u32) -> [(u8, u8); 3] {
        let centre = (f64::from(px) + 0.5, f64::from(py) + 0.5);
        let identity = [[1.0, 0.0], [0.0, 1.0]];
        let [bx, by, bw, bh] = self.pane;
        let pane = rounded_coverage(
            (centre.0 - bx, centre.1 - by),
            (bw, bh),
            self.radii,
            identity,
        );
        let (x, y, w) = apply(self.to_source, centre);
        if pane <= 0.0 || w <= 0.0 {
            return [(255, 255); 3];
        }
        // The derivative's quad edges, one device pixel wide.
        let j = jacobian(self.to_source, centre);
        let edge = (1.0 / j[0][0].hypot(j[0][1]), 1.0 / j[1][0].hypot(j[1][1]));
        let [x0, y0, x1, y1] = self.derivative.extent.map(|v| v as f64);
        let ramp = |v: f64| (0.5 + v).clamp(0.0, 1.0);
        let quad = ramp((x - x0).min(x1 - x) * edge.0) * ramp((y - y0).min(y1 - y) * edge.1);
        self.derivative.over_white(space, x, y, pane * quad)
    }

    /// Every pixel of an RGBA `shot` (`width` wide) against [`at`](Self::at):
    /// how many differ, and the first `limit` described.
    pub(crate) fn check(
        &self,
        shot: &[u8],
        width: u32,
        space: Space,
        limit: usize,
    ) -> (usize, Vec<String>) {
        let height = (shot.len() / 4) as u32 / width;
        let (mut count, mut first) = (0, Vec::new());
        for y in 0..height {
            for x in 0..width {
                let at = ((y * width + x) * 4) as usize;
                let want = self.at(space, x, y);
                let got = &shot[at..at + 3];
                if (0..3).any(|i| !(want[i].0..=want[i].1).contains(&got[i])) {
                    count += 1;
                    if first.len() < limit {
                        first.push(format!("({x}, {y}) {got:?} want {want:?}"));
                    }
                }
            }
        }
        (count, first)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// D64's store holds opaque bytes as they are, and no colour at no
    /// alpha; opaque red blurred to `A = 153` stays red over white.
    #[test]
    fn the_carry_keeps_opaque_bytes_and_red_over_white() {
        for p in 0..=255_u8 {
            assert_eq!(carried(p, 255), p);
            assert_eq!(carried(p, 0), 0);
        }
        let b = carried(153, 153);
        let over = decode(f64::from(b) / 255.0) + (1.0 - 153.0 / 255.0);
        assert!(encode(over) * 255.0 > 254.5, "b {b}");
    }

    /// An opaque texel read whole draws its own bytes; a transparent one
    /// leaves white.
    #[test]
    fn a_whole_texel_draws_its_bytes() {
        let derivative = Derivative::new([0, 0, 2, 2], |x, _| {
            if x == 0 {
                [255.0, 0.0, 0.0, 255.0]
            } else {
                [0.0; 4]
            }
        });
        for space in [Space::Linear, Space::Encoded] {
            assert_eq!(
                derivative.over_white(space, 0.5, 0.5, 1.0),
                [(255, 255), (0, 0), (0, 0)]
            );
            assert_eq!(derivative.over_white(space, 1.5, 0.5, 1.0), [(255, 255); 3]);
        }
    }
}
