//! A resolved gradient baked into a piecewise-linear ramp: what renderers
//! draw.
//!
//! Every CSS Color 4 interpolation space, missing component, hue method,
//! gamut mapping and transition hint is evaluated here, once, into
//! contiguous premultiplied segments in the renderer's storage encoding.
//! Both of `iced_texture_cache`'s backends then evaluate the same ramp
//! with the same arithmetic (the shader, and its Rust port for the
//! software backend): no colour-space maths per pixel.
//!
//! A segment is cut until the chord stays within [`TOLERANCE`] of the
//! exact colour at its midpoint and quarter points, or until it is
//! shorter than [`MIN_PIECE`] line units: a steep hint near a stop is
//! followed however long the stop pair is.
//!
//! A renderer gets a gradient's ramp from
//! [`Resolved::baked_ramp`](super::Resolved::baked_ramp), made once per
//! storage encoding and shared by every draw of that resolution.

use std::sync::{Arc, OnceLock};

use crate::color::{self, Decoder};

use super::resolve::{Encoding, Fill, Geometry, Pair, Resolved};

/// The largest error the chord of a segment may make, in levels of the
/// stored 8-bit value. Under the 0.03 of a level the stored references
/// allow a rounding tie (`gradient_storage`'s `TIE`): at 0.2, a ramp
/// interpolated in sRGB, baked as chords in linear light, stored a level
/// off its reference (black to grey 40: 38 for 37.42).
pub const TOLERANCE: f32 = 0.02 / 255.0;

/// The shortest segment cut, in line units (logical pixels): a box filter
/// over a pixel at 4× scale weighs it at most 1/256, so a chord's error
/// over it stays under a level even across a step.
pub const MIN_PIECE: f64 = 1.0 / 1024.0;

/// The most segments one stop pair is cut into.
const PAIR_PIECES: usize = 4096;

/// One piecewise-linear segment of a baked ramp: premultiplied colours in
/// the ramp's storage encoding.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BakedSegment {
    /// Its start on the gradient line (CSS's position, from `0%`).
    pub start: f64,
    /// Its end (`end > start`).
    pub end: f64,
    /// The colour at `start`.
    pub c0: [f32; 4],
    /// The colour at `end`.
    pub c1: [f32; 4],
}

/// A resolved gradient baked for one storage encoding.
#[derive(Debug, Clone, PartialEq)]
pub struct BakedRamp {
    /// The geometry.
    pub geometry: Geometry,
    /// Whether the gradient box is empty (nothing painted).
    pub empty: bool,
    /// The colour everywhere, when it is one colour (transparent when
    /// empty).
    pub solid: Option<[f32; 4]>,
    /// The colour before `first`.
    pub before: [f32; 4],
    /// The colour at and after `last`.
    pub after: [f32; 4],
    /// The first stop's position.
    pub first: f64,
    /// The last stop's position.
    pub last: f64,
    /// `(first, length)` of a repeating gradient's period.
    pub period: Option<(f64, f64)>,
    /// The average colour over one period (`after` when not repeating).
    pub period_avg: [f32; 4],
    /// Contiguous segments covering `[first, last]`, in order.
    pub segments: Vec<BakedSegment>,
}

impl BakedRamp {
    /// `∫ colour` over the segments.
    fn integral(segments: &[BakedSegment]) -> [f64; 4] {
        let mut sum = [0.0_f64; 4];
        for s in segments {
            let len = s.end - s.start;
            for (i, v) in sum.iter_mut().enumerate() {
                *v += len * 0.5 * (f64::from(s.c0[i]) + f64::from(s.c1[i]));
            }
        }
        sum
    }
}

/// A lazily baked ramp, transparent to [`PartialEq`].
#[derive(Debug, Clone, Default)]
pub(crate) struct BakedCache(Arc<OnceLock<Arc<BakedRamp>>>);

impl PartialEq for BakedCache {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl BakedCache {
    pub(crate) fn get_or_init(&self, init: impl FnOnce() -> BakedRamp) -> &Arc<BakedRamp> {
        self.0.get_or_init(|| Arc::new(init()))
    }
}

fn lerp4(a: [f32; 4], b: [f32; 4], f: f32) -> [f32; 4] {
    std::array::from_fn(|i| a[i] + (b[i] - a[i]) * f)
}

/// Whether `approx` is within [`TOLERANCE`] of `exact` as stored: in
/// encoded levels (an sRGB-encoded target's own values; a linear
/// target's values encoded as its `*Srgb` texture stores them).
fn within_tolerance(approx: [f32; 4], exact: [f32; 4], encoded: bool) -> bool {
    if (approx[3] - exact[3]).abs() > TOLERANCE {
        return false;
    }
    (0..3).all(|ch| {
        if encoded {
            (approx[ch] - exact[ch]).abs() <= TOLERANCE
        } else {
            let e = |v: f32| color::encode_srgb(v.clamp(0.0, 1.0));
            (e(approx[ch]) - e(exact[ch])).abs() <= TOLERANCE
        }
    })
}

/// Whether `c` is an in-gamut premultiplied sRGB colour, where a
/// passthrough decoder is the identity and any convex blend of two such
/// endpoints stays in gamut.
fn in_gamut_premul(c: [f32; 4]) -> bool {
    let a = c[3];
    (0.0..=1.0).contains(&a) && c[..3].iter().all(|v| (0.0..=a).contains(v))
}

struct Cutter<'a> {
    pair: &'a Pair,
    decoder: &'a Decoder,
    length: f64,
    min_piece: f64,
    pieces: usize,
    #[cfg(test)]
    evals: usize,
    out: &'a mut Vec<BakedSegment>,
}

impl Cutter<'_> {
    fn at(&mut self, p: f64) -> [f32; 4] {
        #[cfg(test)]
        {
            self.evals += 1;
        }
        self.decoder.decode(self.pair.mix(p))
    }

    fn position(&self, p: f64) -> f64 {
        if p >= 1.0 {
            self.pair.end
        } else {
            self.pair.start + self.length * p
        }
    }

    /// The segment `p0..p1` of the pair, whose colours at its start and
    /// end are `c0` and `c1`, with `known_mid` already sampled at the
    /// midpoint if a parent probed it.
    fn cut(&mut self, p0: f64, p1: f64, c0: [f32; 4], known_mid: Option<[f32; 4]>, c1: [f32; 4]) {
        let pm = p0.midpoint(p1);
        let splittable = (p1 - p0) * self.length > 2.0 * self.min_piece
            && self.pieces < PAIR_PIECES
            && pm > p0
            && pm < p1;
        if splittable {
            let cm = known_mid.unwrap_or_else(|| self.at(pm));
            let encoded = self.decoder.encode;
            if !within_tolerance(lerp4(c0, c1, 0.5), cm, encoded) {
                self.pieces += 1;
                self.cut(p0, pm, c0, None, cm);
                self.cut(pm, p1, cm, None, c1);
                return;
            }
            let q1 = self.at(p0.midpoint(pm));
            if !within_tolerance(lerp4(c0, c1, 0.25), q1, encoded) {
                self.pieces += 1;
                self.cut(p0, pm, c0, Some(q1), cm);
                self.cut(pm, p1, cm, None, c1);
                return;
            }
            let q3 = self.at(pm.midpoint(p1));
            if !within_tolerance(lerp4(c0, c1, 0.75), q3, encoded) {
                self.pieces += 1;
                self.cut(p0, pm, c0, Some(q1), cm);
                self.cut(pm, p1, cm, Some(q3), c1);
                return;
            }
        }
        let (start, end) = (self.position(p0), self.position(p1));
        if end > start {
            self.out.push(BakedSegment { start, end, c0, c1 });
        }
    }
}

/// Bakes `pair` (from `start` to `end`, `end > start`) into `out`.
fn bake_pair(pair: &Pair, decoder: &Decoder, min_piece: f64, out: &mut Vec<BakedSegment>) {
    let flat = |c: [f32; 4], out: &mut Vec<BakedSegment>| {
        let c = decoder.decode(c);
        out.push(BakedSegment {
            start: pair.start,
            end: pair.end,
            c0: c,
            c1: c,
        });
    };
    if pair.constant() {
        return flat(pair.c0, out);
    }
    // The limits at hint H = 0 and H = 1: steps.
    if pair.hint == 0.0 {
        return flat(pair.c1, out);
    }
    if pair.hint == f32::INFINITY {
        return flat(pair.c0, out);
    }
    // Linear hint in a passthrough space with in-gamut premultiplied stops:
    // every interpolated sample stays in gamut and decodes unchanged, so one
    // segment is exact.
    if decoder.passthrough
        && pair.hint == 1.0
        && in_gamut_premul(pair.c0)
        && in_gamut_premul(pair.c1)
    {
        out.push(BakedSegment {
            start: pair.start,
            end: pair.end,
            c0: decoder.decode(pair.c0),
            c1: decoder.decode(pair.c1),
        });
        return;
    }
    let mut cutter = Cutter {
        pair,
        decoder,
        length: pair.end - pair.start,
        min_piece,
        pieces: 1,
        #[cfg(test)]
        evals: 0,
        out,
    };
    let (c0, c1) = (cutter.at(0.0), cutter.at(1.0));
    cutter.cut(0.0, 1.0, c0, None, c1);
}

/// CSS Images 3 §3.3: the average of the stops evenly spaced over a unit
/// length each (hints dropped).
fn even_average(resolved: &Resolved, decoder: &Decoder) -> [f32; 4] {
    if resolved.pairs.is_empty() {
        return decoder.decode(resolved.after);
    }
    let mut sum = [0.0_f64; 4];
    let mut segments = Vec::new();
    for pair in resolved.pairs.iter() {
        let unit = Pair {
            start: 0.0,
            end: 1.0,
            hint: 1.0,
            ..*pair
        };
        segments.clear();
        bake_pair(&unit, decoder, MIN_PIECE, &mut segments);
        let integral = BakedRamp::integral(&segments);
        for i in 0..4 {
            sum[i] += integral[i];
        }
    }
    let n = resolved.pairs.len() as f64;
    sum.map(|v| (v / n) as f32)
}

/// The average colour over a period shorter than a unit, from `first`,
/// `length` long.
/// Its own segments are cut no finer than [`MIN_PIECE`] units, so a pair
/// a vanishing length long is one chord, whose mean is not the colour's
/// (in a linear encoding, a ramp interpolated in sRGB is no straight line):
/// the pairs are baked stretched so that the period is one unit long.
fn period_average(resolved: &Resolved, decoder: &Decoder, first: f64, length: f64) -> [f32; 4] {
    let mut segments = Vec::new();
    for pair in resolved.pairs.iter() {
        let unit = Pair {
            start: (pair.start - first) / length,
            end: (pair.end - first) / length,
            ..*pair
        };
        if unit.end > unit.start && unit.start.is_finite() && unit.end.is_finite() {
            bake_pair(&unit, decoder, MIN_PIECE, &mut segments);
        }
    }
    BakedRamp::integral(&segments).map(|v| v as f32)
}

pub(crate) fn bake(resolved: &Resolved, encoding: Encoding) -> BakedRamp {
    let decoder = resolved.decoder(encoding);
    let before = decoder.decode(resolved.before);
    let after = decoder.decode(resolved.after);
    let (first, last) = resolved.span;
    let mut segments = Vec::new();
    if matches!(resolved.fill, Fill::None | Fill::PeriodAverage) {
        for pair in resolved.pairs.iter() {
            if pair.end > pair.start && pair.start.is_finite() && pair.end.is_finite() {
                bake_pair(pair, &decoder, MIN_PIECE, &mut segments);
            }
        }
    }
    let period_avg = match resolved.period {
        Some((first, length)) if length < 1.0 => period_average(resolved, &decoder, first, length),
        Some((_, length)) => BakedRamp::integral(&segments).map(|v| (v / length) as f32),
        None => after,
    };
    let solid = match resolved.fill {
        Fill::None => None,
        Fill::Empty => Some([0.0; 4]),
        Fill::Last => Some(after),
        Fill::PeriodAverage => Some(period_avg),
        Fill::EvenAverage => Some(even_average(resolved, &decoder)),
    };
    if let Some(solid) = solid {
        return BakedRamp {
            geometry: Geometry::Solid,
            empty: resolved.fill == Fill::Empty,
            solid: Some(solid),
            before: solid,
            after: solid,
            first: 0.0,
            last: 0.0,
            period: None,
            period_avg: solid,
            segments: Vec::new(),
        };
    }
    BakedRamp {
        geometry: resolved.geometry,
        empty: false,
        solid: None,
        before,
        after,
        first,
        last,
        period: resolved.period,
        period_avg,
        segments,
    }
}

#[cfg(test)]
mod tests {
    use iced_core::{Color, Size};

    use crate::color::{
        ColorSpace, Component, HueMethod, Interpolation, PolarSpace, RectangularSpace, StopColor,
    };
    use crate::gradient::{Encoding, Gradient, LineOffset, Side};

    use super::BakedRamp;

    /// The ramp's colour at `t`, as the renderers evaluate a point.
    fn sample_baked(ramp: &BakedRamp, t: f64) -> [f32; 4] {
        if let Some(solid) = ramp.solid {
            return solid;
        }
        if t < ramp.first {
            return ramp.before;
        }
        if t >= ramp.last {
            return ramp.after;
        }
        let idx = ramp
            .segments
            .partition_point(|s| t >= s.end)
            .min(ramp.segments.len() - 1);
        let s = &ramp.segments[idx];
        let f = ((t - s.start) / (s.end - s.start)).clamp(0.0, 1.0) as f32;
        std::array::from_fn(|i| s.c0[i] + (s.c1[i] - s.c0[i]) * f)
    }

    /// Stored 8-bit level of `v` for `encoding`'s targets.
    fn level(v: f32, encoding: Encoding) -> f32 {
        match encoding {
            Encoding::Linear => crate::color::encode_srgb(v.clamp(0.0, 1.0)) * 255.0,
            Encoding::Srgb => v.clamp(0.0, 1.0) * 255.0,
        }
    }

    /// Exact against the baked chord, in stored levels: the bake's own
    /// tolerance (0.02) plus off-probe chord slack and `f32` rounding.
    fn assert_close(got: [f32; 4], want: [f32; 4], encoding: Encoding, what: &str) {
        for ch in 0..3 {
            let (g, w) = (level(got[ch], encoding), level(want[ch], encoding));
            assert!((g - w).abs() <= 0.05, "{what} ch {ch}: {g:.3} vs {w:.3}");
        }
        assert!((got[3] - want[3]).abs() * 255.0 <= 0.05, "{what} alpha");
    }

    #[test]
    fn every_css_color_4_space_bakes_within_the_tolerance() {
        use RectangularSpace as R;
        let spaces = [
            Interpolation::Rectangular(R::Srgb),
            Interpolation::Rectangular(R::SrgbLinear),
            Interpolation::Rectangular(R::DisplayP3),
            Interpolation::Rectangular(R::DisplayP3Linear),
            Interpolation::Rectangular(R::A98Rgb),
            Interpolation::Rectangular(R::ProphotoRgb),
            Interpolation::Rectangular(R::Rec2020),
            Interpolation::Rectangular(R::Lab),
            Interpolation::Rectangular(R::Oklab),
            Interpolation::Rectangular(R::XyzD50),
            Interpolation::Rectangular(R::XyzD65),
            Interpolation::Polar(PolarSpace::Hsl, HueMethod::Shorter),
            Interpolation::Polar(PolarSpace::Hwb, HueMethod::Longer),
            Interpolation::Polar(PolarSpace::Lch, HueMethod::Increasing),
            Interpolation::Polar(PolarSpace::Oklch, HueMethod::Longer),
        ];
        let p3_cyan = StopColor::new(
            ColorSpace::DisplayP3,
            [0.0, 0.95, 1.0].map(Component::Value),
            Component::Value(0.8),
        )
        .unwrap();
        let oklch_vivid = StopColor::new(
            ColorSpace::Oklch,
            [0.72, 0.28, 145.0].map(Component::Value),
            Component::Value(1.0),
        )
        .unwrap();
        for encoding in [Encoding::Linear, Encoding::Srgb] {
            for interp in spaces {
                let g = Gradient::linear(Side::Right)
                    .stop_at(oklch_vivid, LineOffset::fraction(0.0))
                    .hint(LineOffset::fraction(0.2))
                    .stop_at(p3_cyan, LineOffset::fraction(0.5))
                    .stop_at(
                        Color::from_rgba(0.1, 0.05, 0.4, 0.5),
                        LineOffset::fraction(0.5),
                    )
                    .stop_at(Color::from_rgb(0.95, 0.8, 0.1), LineOffset::fraction(1.0))
                    .with_interpolation(interp);
                let resolved = g.resolve(Size::new(200.0, 40.0)).unwrap();
                let ramp = resolved.baked_ramp(encoding);
                assert!(
                    !ramp.segments.is_empty() && ramp.segments.len() < 1024,
                    "a compact ramp for {encoding:?} {interp:?}: {}",
                    ramp.segments.len()
                );
                for step in 0..=1600 {
                    let u = f64::from(step) * 0.125;
                    if (u - 100.0).abs() < 1e-6 {
                        continue; // the hard stop
                    }
                    assert_close(
                        sample_baked(ramp, u),
                        resolved.sample(u, encoding),
                        encoding,
                        &format!("{encoding:?} {interp:?} u={u}"),
                    );
                }
            }
        }
    }

    /// A steep hint near the start of a long pair is followed to
    /// the pixel, however long the line (the old fixed depth left the
    /// first pixels up to 55 levels off on a 4000 px line).
    #[test]
    fn steep_hints_are_followed_on_long_lines() {
        for (hint, width) in [
            (0.01, 1000.0),
            (0.01, 4000.0),
            (0.05, 4000.0),
            (0.001, 4000.0),
            (0.99, 4000.0),
            (0.5, 100_000.0),
            (0.001, 100_000.0),
        ] {
            let g = Gradient::linear(Side::Right)
                .stop(Color::BLACK)
                .hint(LineOffset::fraction(hint))
                .stop(Color::WHITE);
            let resolved = g.resolve(Size::new(width, 10.0)).unwrap();
            for encoding in [Encoding::Linear, Encoding::Srgb] {
                let ramp = resolved.baked_ramp(encoding);
                // Every segment's chord, point by point, within tolerance
                // or under the shortest piece.
                for s in &ramp.segments {
                    if s.end - s.start <= 2.0 * super::MIN_PIECE {
                        continue;
                    }
                    for k in 1..8 {
                        let u = s.start + (s.end - s.start) * f64::from(k) / 8.0;
                        let f = (f64::from(k) / 8.0) as f32;
                        let chord: [f32; 4] =
                            std::array::from_fn(|i| s.c0[i] + (s.c1[i] - s.c0[i]) * f);
                        // Off the probed points, a chord may err up to
                        // roughly twice the 0.02 tolerance: 0.05 levels.
                        let want = resolved.sample(u, encoding);
                        for ch in 0..3 {
                            let (g, w) = (level(chord[ch], encoding), level(want[ch], encoding));
                            assert!(
                                (g - w).abs() <= 0.05,
                                "H {hint} w {width} {encoding:?} u {u}: {g} vs {w}"
                            );
                        }
                    }
                }
                assert!(ramp.segments.len() < 2000, "{}", ramp.segments.len());
            }
        }
    }

    /// Every pair of a long stop list is cut to the tolerance,
    /// not only the first ones.
    #[test]
    fn long_stop_lists_are_baked_evenly() {
        let mut g = Gradient::linear(Side::Right)
            .with_interpolation(Interpolation::Polar(PolarSpace::Hsl, HueMethod::Longer));
        for i in 0..3000 {
            let c = if i % 2 == 0 {
                Color::from_rgb(1.0, 0.0, 0.0)
            } else {
                Color::from_rgb(0.0, 0.0, 1.0)
            };
            g = g.stop(c);
        }
        let resolved = g.resolve(Size::new(300_000.0, 10.0)).unwrap();
        let ramp = resolved.baked_ramp(Encoding::Srgb);
        // The last pair as well as the first.
        for u in [5.0, 25.0, 299_905.0, 299_975.0] {
            assert_close(
                sample_baked(ramp, u),
                resolved.sample(u, Encoding::Srgb),
                Encoding::Srgb,
                &format!("u {u}"),
            );
        }
    }

    #[test]
    fn solid_and_translucent_stops_keep_the_srgb_encoding() {
        let gray = Color::from_rgb8(128, 128, 128);
        let solid = Gradient::linear(Side::Right)
            .stop(gray)
            .resolve(Size::new(10.0, 10.0))
            .unwrap();
        let ramp = solid.baked_ramp(Encoding::Srgb);
        let fill = sample_baked(ramp, 5.0);
        assert_eq!(ramp.before, fill);
        assert_eq!(ramp.after, fill);
        for &v in &fill[..3] {
            assert!((v - 128.0 / 255.0).abs() < 1e-6, "{v}");
        }
        assert_eq!(fill[3], 1.0);

        let translucent = Gradient::linear(Side::Right)
            .stop(Color::from_rgba8(128, 64, 255, 0.5))
            .stop(Color::from_rgba8(200, 128, 32, 0.75))
            .resolve(Size::new(100.0, 10.0))
            .unwrap();
        let ramp = translucent.baked_ramp(Encoding::Srgb);
        for step in 0..=100 {
            let u = f64::from(step);
            assert_close(
                sample_baked(ramp, u),
                translucent.sample(u, Encoding::Srgb),
                Encoding::Srgb,
                &format!("u {u}"),
            );
        }
    }

    #[test]
    fn a_single_hard_stop_and_step_hints_bake_exactly() {
        let hard = Gradient::linear(Side::Right)
            .stop_at(Color::from_rgb(1.0, 0.0, 0.0), LineOffset::fraction(0.5))
            .stop_at(Color::from_rgb(0.0, 0.0, 1.0), LineOffset::fraction(0.5))
            .resolve(Size::new(100.0, 10.0))
            .unwrap();
        let ramp = hard.baked_ramp(Encoding::Linear);
        assert_eq!(ramp.segments.len(), 0);
        assert_eq!((ramp.first, ramp.last), (50.0, 50.0));
        assert_eq!(sample_baked(ramp, 49.9), ramp.before);
        assert_eq!(sample_baked(ramp, 50.0), ramp.after);

        let h0 = Gradient::linear(Side::Right)
            .stop_at(Color::BLACK, LineOffset::fraction(0.0))
            .hint(LineOffset::fraction(0.0))
            .stop_at(Color::WHITE, LineOffset::fraction(1.0))
            .resolve(Size::new(100.0, 10.0))
            .unwrap();
        let r0 = h0.baked_ramp(Encoding::Linear);
        assert_eq!(r0.segments.len(), 1);
        assert_eq!(r0.segments[0].c0, [1.0; 4]);
    }

    /// A zero period: the evenly spaced average (CSS Images 3 §3.3),
    /// `rgb(75% 50% 75%)` for red, white, blue in sRGB.
    #[test]
    fn a_zero_period_is_the_evenly_spaced_average() {
        let g = Gradient::linear(Side::Right)
            .stop_at(Color::from_rgb(1.0, 0.0, 0.0), LineOffset::px(10.0))
            .stop_at(Color::WHITE, LineOffset::px(10.0))
            .stop_at(Color::from_rgb(0.0, 0.0, 1.0), LineOffset::px(10.0))
            .with_repeating(true)
            .resolve(Size::new(100.0, 10.0))
            .unwrap();
        let c = g.sample(3.0, Encoding::Srgb);
        for (got, want) in c.iter().zip([0.75, 0.5, 0.75, 1.0]) {
            // Exact but for the bake's tolerance (0.02/255): CPU arithmetic.
            assert!((got - want).abs() < super::TOLERANCE + 1e-6, "{c:?}");
        }
    }

    /// Reference eager cutter (always evaluates `q1` and `q3` before checking
    /// `cm`, and evaluates `at(0.5)` up front) for comparing evaluation counts.
    struct EagerCutter<'a> {
        pair: &'a super::Pair,
        decoder: &'a crate::color::Decoder,
        length: f64,
        min_piece: f64,
        pieces: usize,
        evals: usize,
        out: Vec<super::BakedSegment>,
    }

    impl EagerCutter<'_> {
        fn at(&mut self, p: f64) -> [f32; 4] {
            self.evals += 1;
            self.decoder.decode(self.pair.mix(p))
        }

        fn cut(&mut self, p0: f64, p1: f64, c0: [f32; 4], cm: [f32; 4], c1: [f32; 4]) {
            let pm = p0.midpoint(p1);
            let splittable = (p1 - p0) * self.length > 2.0 * self.min_piece
                && self.pieces < super::PAIR_PIECES
                && pm > p0
                && pm < p1;
            if splittable {
                let q1 = self.at(p0.midpoint(pm));
                let q3 = self.at(pm.midpoint(p1));
                let encoded = self.decoder.encode;
                let ok = super::within_tolerance(super::lerp4(c0, c1, 0.5), cm, encoded)
                    && super::within_tolerance(super::lerp4(c0, c1, 0.25), q1, encoded)
                    && super::within_tolerance(super::lerp4(c0, c1, 0.75), q3, encoded);
                if !ok {
                    self.pieces += 1;
                    self.cut(p0, pm, c0, q1, cm);
                    self.cut(pm, p1, cm, q3, c1);
                    return;
                }
            }
            let pos = |p: f64| {
                if p >= 1.0 {
                    self.pair.end
                } else {
                    self.pair.start + self.length * p
                }
            };
            let (start, end) = (pos(p0), pos(p1));
            if end > start {
                self.out.push(super::BakedSegment { start, end, c0, c1 });
            }
        }
    }

    /// Lazy quarter-point probing with `known_mid` memoisation skips
    /// quarter-point evaluations whenever the midpoint already fails and
    /// reuses probed quarter points as child midpoints, keeping identical
    /// `TOLERANCE` accuracy with fewer `at()` evaluations than eager probing.
    #[test]
    fn lazy_cut_with_known_mid_reduces_evaluations_with_identical_accuracy() {
        // Steep hint hitting `MIN_PIECE` leaves, plus polar Oklch longer-hue
        // S-curve: exercises midpoint-fail skips, `q1`-fail skips, and `known_mid` reuse.
        let steep = Gradient::linear(Side::Right)
            .stop(Color::BLACK)
            .hint(LineOffset::fraction(0.001))
            .stop(Color::WHITE)
            .resolve(Size::new(4000.0, 10.0))
            .unwrap();
        let polar = Gradient::linear(Side::Right)
            .stop(Color::from_rgb(1.0, 0.0, 0.0))
            .stop(Color::from_rgb(0.0, 0.0, 1.0))
            .with_interpolation(Interpolation::Polar(PolarSpace::Oklch, HueMethod::Longer))
            .resolve(Size::new(200.0, 10.0))
            .unwrap();

        let mut total_lazy = 0;
        let mut total_eager = 0;
        for resolved in [&steep, &polar] {
            for encoding in [Encoding::Linear, Encoding::Srgb] {
                let decoder = resolved.decoder(encoding);
                for pair in resolved.pairs.iter() {
                    let mut lazy_out = Vec::new();
                    let mut cutter = super::Cutter {
                        pair,
                        decoder: &decoder,
                        length: pair.end - pair.start,
                        min_piece: super::MIN_PIECE,
                        pieces: 1,
                        evals: 0,
                        out: &mut lazy_out,
                    };
                    let (c0, c1) = (cutter.at(0.0), cutter.at(1.0));
                    cutter.cut(0.0, 1.0, c0, None, c1);
                    let lazy_count = cutter.evals;

                    let mut eager = EagerCutter {
                        pair,
                        decoder: &decoder,
                        length: pair.end - pair.start,
                        min_piece: super::MIN_PIECE,
                        pieces: 1,
                        evals: 0,
                        out: Vec::new(),
                    };
                    let (ec0, ecm, ec1) = (eager.at(0.0), eager.at(0.5), eager.at(1.0));
                    eager.cut(0.0, 1.0, ec0, ecm, ec1);

                    assert_eq!(
                        lazy_out, eager.out,
                        "lazy memoised cut must produce the exact same segments"
                    );
                    assert!(
                        lazy_count <= eager.evals,
                        "lazy evals {lazy_count} must not exceed eager evals {}",
                        eager.evals,
                    );
                    total_lazy += lazy_count;
                    total_eager += eager.evals;
                }
            }
        }
        assert!(
            total_lazy < total_eager,
            "lazy memoised cut should perform strictly fewer evaluations ({total_lazy} vs {total_eager})"
        );
    }
}
