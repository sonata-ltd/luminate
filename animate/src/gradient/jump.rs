//! Where the colour along a gradient's line jumps (D89): hard stops,
//! repeated stops, a repeating line's wrap, a conic gradient's seam.
//!
//! The footprint filter integrates the colour against a weight; where the
//! colour jumps, the weight's mass on either side must be exact, or the
//! pixel takes some of the other side's colour (0.0012 of white in a black
//! wedge of the repeating conic checker, takeover 37, D89). These functions
//! find the jumps a range of the line holds, in the coordinate the filter
//! integrates in ([`filter`](super::filter)'s `integral`: the conic turn
//! unwrapped, a repeating line's periods), and bound the colour's
//! oscillation the jumps contribute over a range. The shader computes the
//! same (`gradient.wgsl`, "jumps").

// Mirrored by the shader operation for operation. `!(x < b)` is meant:
// true for a NaN, which `x >= b` is not.
#![allow(clippy::many_single_char_names, clippy::neg_cmp_op_on_partial_ord)]

use super::field::Field;
use super::filter::{find, find_in_period};
use super::resolve::{Resolved, sample_in, sample_in_f64, wrap_into_period};

/// The largest difference of any channel between two colours.
fn gap(a: [f32; 4], b: [f32; 4]) -> f32 {
    let mut most = 0.0_f32;
    for i in 0..4 {
        most = most.max((a[i] - b[i]).abs());
    }
    most
}

impl Resolved {
    /// The bare line's colour just below `x` (no period, no turn): the
    /// pad before the first stop, else the segment that ends at or after
    /// `x` and starts before it (past zero-length segments at `x`).
    fn left_of(&self, x: f32) -> [f32; 4] {
        let segments = &self.segments;
        let Some(first) = segments.first() else {
            return self.before;
        };
        if x <= first.start {
            return self.before;
        }
        let mut k = find(segments, x);
        while k > 0 && segments[k].start >= x {
            k -= 1;
        }
        sample_in(&segments[k], x, &self.decoder)
    }

    /// The bare line's colour at `x`, right-continuous (as
    /// [`sample`](Self::sample) without the period).
    fn right_of(&self, x: f32) -> [f32; 4] {
        let segments = &self.segments;
        let (Some(first), Some(last)) = (segments.first(), segments.last()) else {
            return self.after;
        };
        if x >= last.end {
            return self.after;
        }
        if x < first.start {
            return self.before;
        }
        sample_in(&segments[find(segments, x)], x, &self.decoder)
    }

    /// The bare line's jump at `x` (0 where none).
    pub(crate) fn jump_size_at(&self, x: f32) -> f32 {
        gap(self.left_of(x), self.right_of(x))
    }

    /// The first position strictly within `(a, b)` of the bare line where
    /// its colour jumps, and by how much (the largest channel's jump). The
    /// candidates are the segments' bounds; with `pads` false the line's
    /// two ends are not (a repeating line's wrap, taken by its caller).
    fn line_jump(&self, a: f32, b: f32, pads: bool) -> Option<(f32, f32)> {
        let segments = &self.segments;
        let n = segments.len();
        let (first, last) = (segments.first()?, segments.last()?);
        let position = |k: usize| {
            if k < n { segments[k].start } else { last.end }
        };
        let mut k = if a < first.start {
            0
        } else {
            find(segments, a) + 1
        };
        let mut previous = f32::NAN;
        while k <= n {
            let x = position(k);
            if !(x < b) {
                break;
            }
            let end = x == first.start || x == last.end;
            if x > a && x != previous && (pads || !end) {
                let m = self.jump_size_at(x);
                if m > 0.0 {
                    return Some((x, m));
                }
            }
            previous = x;
            k += 1;
        }
        None
    }

    /// A repeating line's jump at its wrap: the colour at the end of a
    /// period against its start. `0` for a line that does not repeat.
    pub(crate) fn wrap_jump(&self) -> f32 {
        match (self.period, self.segments.last()) {
            (Some(period), Some(last)) => gap(self.left_of(last.end), self.right_of(period.first)),
            _ => 0.0,
        }
    }

    /// The colour of the line (repeated, if it repeats) just below `u`.
    fn repeated_left(&self, u: f32) -> [f32; 4] {
        let Some(period) = self.period else {
            return self.left_of(u);
        };
        let r = wrap_into_period(
            f64::from(u),
            f64::from(period.first),
            f64::from(period.length),
        );
        if r == f64::from(period.first) {
            match self.segments.last() {
                Some(last) => self.left_of(last.end),
                None => self.before,
            }
        } else {
            let segments = &self.segments;
            let mut k = find_in_period(segments, r);
            while k > 0 && f64::from(segments[k].start) >= r {
                k -= 1;
            }
            sample_in_f64(&segments[k], r, &self.decoder)
        }
    }

    /// The colour of the line (repeated, if it repeats) at `u`.
    fn repeated_right(&self, u: f32) -> [f32; 4] {
        match self.period {
            Some(period) => {
                let r = wrap_into_period(
                    f64::from(u),
                    f64::from(period.first),
                    f64::from(period.length),
                );
                self.sample_line_f64(r, true)
            }
            None => self.right_of(u),
        }
    }

    /// The first jump strictly within `(a, b)` of the line repeated by its
    /// period (if it repeats). `None` once `f32` no longer tells one period
    /// from the next.
    fn repeated_jump(&self, a: f32, b: f32) -> Option<(f32, f32)> {
        let Some(period) = self.period else {
            return self.line_jump(a, b, true);
        };
        let (f, l) = (period.first, period.length);
        if !(l > 0.0) || !a.is_finite() || !b.is_finite() {
            return None;
        }
        let wrap = self.wrap_jump();
        // A line that never jumps within a period nor at its wrap: none
        // (without walking every period of a wide range).
        if wrap == 0.0 && self.line_jump(f, f + l, false).is_none() {
            return None;
        }
        let mut j = ((a - f) / l).floor();
        let first = j;
        loop {
            let base = f + j * l;
            if !(base < b) {
                return None;
            }
            // Two whole periods walked and none placed (far along the
            // line, `f32` no longer resolves a period): the range holds a
            // jump all the same, at a place `f32` cannot give. Its middle,
            // and the period's largest jump (callers that walk the jumps
            // one by one never ask over a whole period).
            if j - first >= 2.0 {
                let inner = self.line_jump(f, f + l, false).map_or(0.0, |(_, m)| m);
                return Some((0.5 * a + 0.5 * b, wrap.max(inner)));
            }
            if base > a && wrap > 0.0 {
                return Some((base, wrap));
            }
            let shift = j * l;
            // Moved back by the shift, a jump can round to or below `a`
            // far along the line: only one strictly within `(a, b)`.
            let (mut from, to) = ((a - shift).max(f), (b - shift).min(f + l));
            while let Some((x, m)) = self.line_jump(from, to, false) {
                let y = x + shift;
                if y > a && y < b {
                    return Some((y, m));
                }
                from = x;
            }
            if j + 1.0 == j {
                return None;
            }
            j += 1.0;
        }
    }

    /// The conic seam's jump: the colour at the end of the turn against
    /// its start. `0` for every other field.
    pub(crate) fn seam_jump(&self) -> f32 {
        if self.field.is_conic() {
            gap(self.repeated_left(360.0), self.repeated_right(0.0))
        } else {
            0.0
        }
    }

    /// The first position strictly within `(a, b)` where the colour the
    /// filter integrates jumps, and by how much (the largest channel's
    /// jump): in the filter's coordinate — a conic gradient's angle
    /// unwrapped (the seam at every whole turn), a repeating line's `t`
    /// (its wrap at every period's start). `None` for a solid, an empty
    /// range, or none there.
    #[must_use]
    pub(crate) fn next_jump(&self, a: f32, b: f32) -> Option<(f32, f32)> {
        if self.solid.is_some() || !(a < b) {
            return None;
        }
        if !self.field.is_conic() {
            return self.repeated_jump(a, b);
        }
        if !a.is_finite() || !b.is_finite() {
            return None;
        }
        let seam = self.seam_jump();
        let mut j = (a / 360.0).floor();
        loop {
            let base = j * 360.0;
            if !(base < b) {
                return None;
            }
            if base > a && seam > 0.0 {
                return Some((base, seam));
            }
            let (mut from, to) = ((a - base).max(0.0), (b - base).min(360.0));
            while let Some((x, m)) = self.repeated_jump(from, to) {
                let y = x + base;
                if y > a && y < b {
                    return Some((y, m));
                }
                from = x;
            }
            if j + 1.0 == j {
                return None;
            }
            j += 1.0;
        }
    }

    /// The jumps of one period (a repeating line's, inner and wrap), summed.
    fn period_jumps(&self) -> f32 {
        let Some(period) = self.period else {
            return 0.0;
        };
        let mut total = self.wrap_jump();
        let mut at = period.first;
        let end = period.first + period.length;
        while let Some((x, m)) = self.line_jump(at, end, false) {
            total += m;
            at = x;
        }
        total
    }

    /// A bound on the oscillation the colour's jumps give it over `(a, b)`
    /// (the filter's coordinate, as [`next_jump`](Self::next_jump)): the
    /// sum of the jumps there, at most 1 (every channel lies in `[0, 1]`).
    /// Over a range of more than two periods (or turns), the sum of one
    /// period's jumps times the periods it meets: a bound, as large as the
    /// sum, found without walking each.
    #[must_use]
    pub(crate) fn jumps_within(&self, a: f32, b: f32) -> f32 {
        if self.solid.is_some() || !(a < b) {
            return 0.0;
        }
        if !(b - a).is_finite() {
            return 1.0;
        }
        let per = |length: f32, total: f32| (total * ((b - a) / length + 2.0)).min(1.0);
        if self.field.is_conic() && b - a > 720.0 {
            let mut turn = self.seam_jump();
            if let Some(period) = self.period {
                turn += self.period_jumps() * (360.0 / period.length + 2.0);
            } else {
                let mut at = 0.0;
                while let Some((x, m)) = self.line_jump(at, 360.0, true) {
                    turn += m;
                    at = x;
                }
            }
            return per(360.0, turn);
        }
        if let Some(period) = self.period
            && b - a > 2.0 * period.length
        {
            let mut total = self.period_jumps();
            if self.field.is_conic() {
                // The seam too, at most once a turn the range meets.
                total += self.seam_jump();
            }
            return per(period.length, total);
        }
        let mut total = 0.0;
        let mut at = a;
        // `next_jump` returns positions strictly past `at`: the walk advances.
        while let Some((x, m)) = self.next_jump(at, b) {
            total += m;
            if total >= 1.0 {
                return 1.0;
            }
            at = x;
        }
        total
    }

    /// The range of the filter's coordinate the pixel at `rel` (from the
    /// field's origin; `jacobian` its columns) can put weight on: the
    /// values `t` takes over the pixel's parallelogram, together with the
    /// trapezoid the affine model ([`filter`](super::filter)'s `filtered`)
    /// spreads `t` over, widened on both sides by how far that model
    /// reaches past the pixel's own values (its sub-footprints reach no
    /// further). For a conic gradient, unwrapped about the pixel's centre;
    /// the whole turn about it where the pixel holds the centre. `None`
    /// where it is not finite.
    #[must_use]
    pub(crate) fn t_range(&self, rel: [f32; 2], jacobian: [[f32; 2]; 2]) -> Option<(f32, f32)> {
        let [j0, j1] = jacobian;
        let corner = |dx: f32, dy: f32| {
            [
                rel[0] + j0[0] * dx + j1[0] * dy,
                rel[1] + j0[1] * dx + j1[1] * dy,
            ]
        };
        let corners = [
            corner(-0.5, -0.5),
            corner(0.5, -0.5),
            corner(0.5, 0.5),
            corner(-0.5, 0.5),
        ];
        let s = self.field.t_at(rel);
        let g = self.field.gradient_at(rel);
        let alpha = g[0] * j0[0] + g[1] * j0[1];
        let beta = g[0] * j1[0] + g[1] * j1[1];
        let outer = 0.5 * alpha.abs() + 0.5 * beta.abs();
        let range = match self.field {
            Field::Conic { .. } => {
                let cross = |a: [f32; 2], b: [f32; 2]| a[0] * b[1] - a[1] * b[0];
                // Inside the parallelogram (either orientation): the centre.
                let sides: [f32; 4] = std::array::from_fn(|i| {
                    let (a, b) = (corners[i], corners[(i + 1) % 4]);
                    cross([b[0] - a[0], b[1] - a[1]], [-a[0], -a[1]])
                });
                let holds = sides.iter().all(|&v| v >= 0.0) || sides.iter().all(|&v| v <= 0.0);
                if holds {
                    (s - 180.0, s + 180.0)
                } else {
                    let (mut lo, mut hi) = (s, s);
                    for c in corners {
                        let mut d = self.field.t_at(c) - s;
                        if d > 180.0 {
                            d -= 360.0;
                        } else if d < -180.0 {
                            d += 360.0;
                        }
                        lo = lo.min(s + d);
                        hi = hi.max(s + d);
                    }
                    let over = ((s + outer) - hi).max(lo - (s - outer)).max(0.0);
                    ((lo - over).min(s - outer), (hi + over).max(s + outer))
                }
            }
            Field::Radial { .. } | Field::ZeroWidth { .. } | Field::RadialWindow { .. } => {
                // `t` is convex: at least the affine model's least, at most
                // the corners' most.
                let most = corners
                    .iter()
                    .fold(s + outer, |m, &c| m.max(self.field.t_at(c)));
                (
                    if matches!(self.field, Field::RadialWindow { .. }) {
                        s - outer
                    } else {
                        (s - outer).max(0.0)
                    },
                    most,
                )
            }
            Field::Linear { .. } | Field::Solid => (s - outer, s + outer),
        };
        (range.0.is_finite() && range.1.is_finite()).then_some(range)
    }

    /// A bound on how far the colour's jumps make it vary over the pixel
    /// (or part of one) at `rel` from the field's origin, `jacobian` its
    /// columns in box units, as [`pixel_local`](Self::pixel_local) takes
    /// it: the sum of the jumps (the largest channel's, premultiplied)
    /// where the filter can put the pixel's weight, at most 1; 0 where the
    /// colour does not jump there (D89). 1 where the range is not finite.
    /// A renderer bounds its error at a pixel the painted shape covers in
    /// part with it: the colour averaged over the whole cell, times the
    /// share covered, is off from the covered part's integral by at most
    /// the cell's area times `min(k, 1 − k)` times this (plus the smooth
    /// part's variation, which the jumps' bound does not cover).
    #[must_use]
    pub fn jump_bound(&self, rel: [f32; 2], jacobian: [[f32; 2]; 2]) -> f32 {
        if self.solid.is_some() {
            return 0.0;
        }
        match self.t_range(rel, jacobian) {
            Some((lo, hi)) => self.jumps_within(lo, hi),
            None => 1.0,
        }
    }

    /// Every position strictly within `(a, b)` where the colour the
    /// filter integrates jumps (the filter's coordinate, as
    /// `next_jump` walks them, in order): where a
    /// renderer looks for the pixels [`jump_bound`](Self::jump_bound) is
    /// positive at. `None` past `limit` of them (or where `f32` no longer
    /// places them apart).
    #[must_use]
    pub fn jump_positions(&self, a: f32, b: f32, limit: usize) -> Option<Vec<f32>> {
        let mut out = Vec::new();
        let mut at = a;
        while let Some((x, _)) = self.next_jump(at, b) {
            if out.len() >= limit || !(x > at) {
                return None;
            }
            out.push(x);
            at = x;
        }
        Some(out)
    }

    /// Whether the colour jumps anywhere the pixel at `rel` can put
    /// weight ([`t_range`](Self::t_range)); `true` where that is not known.
    #[must_use]
    pub(crate) fn jumps_in_pixel(&self, rel: [f32; 2], jacobian: [[f32; 2]; 2]) -> bool {
        // Exactly when the bound is positive (every jump found has a
        // positive size); the shader decides it so, from its one bound.
        self.jump_bound(rel, jacobian) > 0.0
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Gradient, LineOffset, Position};
    use iced_core::{Color, Degrees, Size};

    /// The repeating conic checker of `gradient_evidence` (black 0–15°,
    /// white 15–30°, from 0° at the centre of a 96 × 64 box).
    fn checker() -> super::Resolved {
        Gradient::conic(Degrees(0.0), Position::center())
            .stop_at(Color::BLACK, LineOffset::amount(0.0))
            .stop_at(Color::BLACK, LineOffset::amount(15.0))
            .stop_at(Color::WHITE, LineOffset::amount(15.0))
            .stop_at(Color::WHITE, LineOffset::amount(30.0))
            .with_repeating(true)
            .resolve(Size::new(96.0, 64.0))
            .expect("resolves")
    }

    /// The checker's jumps: every 15°, the seam (0°) included, each a whole
    /// step of every colour channel; none strictly inside a wedge.
    #[test]
    fn the_checker_jumps_every_fifteen_degrees() {
        let g = checker();
        assert_eq!(g.next_jump(0.0, 100.0), Some((15.0, 1.0)));
        assert_eq!(g.next_jump(15.0, 100.0), Some((30.0, 1.0)));
        assert_eq!(g.next_jump(260.0, 280.0), Some((270.0, 1.0)));
        assert_eq!(g.next_jump(-1.0, 1.0), Some((0.0, 1.0)));
        assert_eq!(g.next_jump(359.0, 361.0), Some((360.0, 1.0)));
        assert_eq!(g.next_jump(270.0, 285.0), None);
        assert_eq!(g.next_jump(270.5, 284.9), None);
        // Over a range of more than two periods, a bound from one period's
        // jumps: at most 1.
        assert_eq!(g.jumps_within(0.0, 100.0), 1.0);
        assert_eq!(g.jumps_within(271.0, 284.0), 0.0);
    }

    /// A linear line with hard stops jumps at them and nowhere else; its
    /// pads jump where the first and last colours differ from them.
    #[test]
    fn hard_stops_jump_and_smooth_ones_do_not() {
        let red = Color::from_rgb(1.0, 0.0, 0.0);
        let blue = Color::from_rgb(0.0, 0.0, 1.0);
        let g = Gradient::linear(Degrees(90.0))
            .stop_at(red, LineOffset::amount(10.0))
            .stop_at(blue, LineOffset::amount(10.0))
            .stop_at(red, LineOffset::amount(50.0))
            .resolve(Size::new(100.0, 10.0))
            .expect("resolves");
        // Positions are measured from the first stop (see `Field`).
        let (x, m) = g.next_jump(-5.0, 30.0).expect("the hard stop");
        assert_eq!((x, m), (0.0, 1.0));
        assert_eq!(g.next_jump(0.0, 39.0), None, "a smooth blue–red ramp");
        // A pad continues its stop's colour: no jump at either end.
        assert_eq!(g.next_jump(30.0, 80.0), None);
    }

    /// D89, found building it: the conic seam's pixel (76, 2) at 1.5× of
    /// "conic from 20deg at 40% 55%" (`gradient_evidence`), some 53 reaches
    /// from the centre. The fan of signed triangles from the centre (exact
    /// near it) cancels here: alpha 1.00024, its colour ~6e-4 off; by area
    /// in each angle (`conic_sweep`) it is the reference's
    /// (`gradient_reference`, encoded: 0.988 951 6, 0.003 300 8,
    /// 0.011 048 4) to a few millionths.
    #[test]
    fn a_seam_pixel_far_out_is_its_area_in_each_angle() {
        let g = Gradient::conic(
            Degrees(20.0),
            Position::new(
                crate::values::LengthPercentage::fraction(0.4),
                crate::values::LengthPercentage::fraction(0.55),
            ),
        )
        .stop(Color::from_rgb(1.0, 0.0, 0.0))
        .stop(Color::from_rgb(1.0, 1.0, 0.0))
        .stop(Color::from_rgb(0.0, 0.0, 1.0))
        .resolve_for(Size::new(96.0, 64.0), super::super::Encoding::Srgb)
        .expect("resolves");
        let inverse = 1.0 / 1.5;
        let rel = [76.5 * inverse - 38.4, 2.5 * inverse - 35.2];
        let jacobian = [[inverse, 0.0], [0.0, inverse]];
        assert!(g.jumps_in_pixel(rel, jacobian), "the seam");
        let c = g.pixel_local(rel, jacobian);
        let want = [0.988_951_6, 0.003_300_8, 0.011_048_4, 1.0];
        for i in 0..4 {
            assert!((c[i] - want[i]).abs() < 2e-5, "channel {i}: {c:?}");
        }
    }

    /// D89: `conic_sweep` (by area in each angle) against an `f64` midpoint
    /// sum, on random pixel-like footprints (not needle-thin) within a few
    /// reaches of the centre, where the fan of signed triangles it
    /// replaces off the centre was measured up to 2e-3 off (blue 0.619 76
    /// against 0.621 80; the sweep 0.621 797), and the sweep itself with
    /// 8 even pieces 8.2e-4 (now none wider than 2°: 3.6e-6). A conic
    /// red–blue–red turn: blue is the triangle `1 − |t/180 − 1|`,
    /// continuous at the seam.
    #[test]
    fn the_sweep_is_the_area_in_each_angle() {
        let g = Gradient::conic(Degrees(30.0), Position::center())
            .stop(Color::from_rgb(1.0, 0.0, 0.0))
            .stop(Color::from_rgb(0.0, 0.0, 1.0))
            .stop(Color::from_rgb(1.0, 0.0, 0.0))
            .resolve_for(Size::new(40.0, 40.0), super::super::Encoding::Srgb)
            .expect("resolves");
        let mut seed = 12345_u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % 10_000) as f32 / 10_000.0
        };
        let mut worst = (0.0_f64, String::new());
        let mut measured = 0;
        for _ in 0..200 {
            let rel = [next() * 8.0 - 4.0, next() * 8.0 - 4.0];
            let j = [
                [next() * 4.0 - 2.0, next() * 4.0 - 2.0],
                [next() * 1.0 - 0.5, next() * 1.0 - 0.5],
            ];
            let reach = f32::midpoint(j[0][0].hypot(j[0][1]), j[1][0].hypot(j[1][1]));
            let det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
            if det.abs() < 0.2 * j[0][0].hypot(j[0][1]) * j[1][0].hypot(j[1][1]) {
                continue;
            }
            let Some(s) = g.conic_sweep(rel, j, reach) else {
                continue;
            };
            measured += 1;
            let n = 300;
            let mut sum = 0.0_f64;
            for a in 0..n {
                for b in 0..n {
                    let (u, v) = (
                        (f64::from(a) + 0.5) / f64::from(n) - 0.5,
                        (f64::from(b) + 0.5) / f64::from(n) - 0.5,
                    );
                    let x = f64::from(rel[0]) + f64::from(j[0][0]) * u + f64::from(j[1][0]) * v;
                    let y = f64::from(rel[1]) + f64::from(j[0][1]) * u + f64::from(j[1][1]) * v;
                    let t = (x.atan2(-y).to_degrees() - 30.0).rem_euclid(360.0);
                    sum += 1.0 - (t / 180.0 - 1.0).abs();
                }
            }
            let truth = sum / f64::from(n * n);
            let d = (f64::from(s[2]) - truth).abs();
            if d > worst.0 {
                worst = (
                    d,
                    format!("rel {rel:?} j {j:?}: sweep {s:?}, truth blue {truth}"),
                );
            }
            assert!((s[3] - 1.0).abs() < 1e-5, "alpha {s:?}");
        }
        eprintln!(
            "sweep vs f64: worst {:e} over {measured}: {}",
            worst.0, worst.1
        );
        assert!(measured > 50, "{measured}");
        assert!(worst.0 < 2e-5, "{:e}: {}", worst.0, worst.1);
    }

    /// Build round, found by `gradient_evidence` (Discontinuous 7 levels,
    /// pixel (49, 5) of "conic from 20deg at 40% 55%" at 1×): the seam
    /// pixels near it, over their exact angles, against an `f64` midpoint
    /// sum. The sweep's piece just below the seam (angles unwrapped below
    /// 0) took the line's start pad, red, for the end's blue: red 0.8187
    /// for 0.7904. Fail-first: red before `sample_unwrapped`.
    #[test]
    fn seam_pixels_take_each_side_of_the_seam() {
        let g = Gradient::conic(
            Degrees(20.0),
            Position::new(
                crate::values::LengthPercentage::fraction(0.4),
                crate::values::LengthPercentage::fraction(0.55),
            ),
        )
        .stop(Color::from_rgb(1.0, 0.0, 0.0))
        .stop(Color::from_rgb(1.0, 1.0, 0.0))
        .stop(Color::from_rgb(0.0, 0.0, 1.0))
        .resolve_for(Size::new(96.0, 64.0), super::super::Encoding::Srgb)
        .expect("resolves");
        for (px, py) in [
            (49.5_f32, 5.5_f32),
            (48.5, 5.5),
            (50.5, 5.5),
            (49.5, 4.5),
            (49.5, 6.5),
        ] {
            let rel = [px - 38.4, py - 35.2];
            let jacobian = [[1.0, 0.0], [0.0, 1.0]];
            let reach = 1.0;
            let sweep = g.conic_sweep(rel, jacobian, reach);
            let fan = g.conic_fan(rel, jacobian, reach);
            let n = 2000;
            let mut sum = [0.0_f64; 4];
            for a in 0..n {
                for b in 0..n {
                    let x = f64::from(rel[0]) + (f64::from(a) + 0.5) / f64::from(n) - 0.5;
                    let y = f64::from(rel[1]) + (f64::from(b) + 0.5) / f64::from(n) - 0.5;
                    let t = (x.atan2(-y).to_degrees() - 20.0).rem_euclid(360.0);
                    let c = g.sample(t as f32);
                    for k in 0..4 {
                        sum[k] += f64::from(c[k]);
                    }
                }
            }
            let truth = sum.map(|v| v / f64::from(n * n));
            let got = g.pixel_local(rel, jacobian);
            eprintln!("seam ({px}, {py}): {got:?} sweep {sweep:?} fan {fan:?} truth {truth:?}");
            for k in 0..4 {
                // The midpoint sum's own error at a straight edge: ~1/n².
                assert!(
                    (f64::from(got[k]) - truth[k]).abs() < 2e-4,
                    "({px}, {py}) channel {k}: {got:?} against {truth:?}"
                );
            }
        }
    }

    /// Build round (D89 for radial gradients): a pixel across a radial
    /// hard stop far from the centre (no `near`, no `curves_across`) is
    /// taken over its exact radii (`radial_disk`): its colour is the areas
    /// on each side of the circle, against an `f64` midpoint sum, where
    /// the affine trapezoid takes the circle as straight.
    #[test]
    fn a_pixel_across_a_radial_hard_stop_is_its_area_on_each_side() {
        let g = Gradient::radial(
            super::super::RadialShape::circle(super::super::CircleSize::Radius(
                crate::values::LengthPercentage::px(200.0),
            ))
            .with_center(Position::new(
                crate::values::LengthPercentage::px(0.0),
                crate::values::LengthPercentage::px(0.0),
            )),
        )
        .stop_at(Color::BLACK, LineOffset::amount(0.0))
        .stop_at(Color::BLACK, LineOffset::amount(90.0))
        .stop_at(Color::WHITE, LineOffset::amount(90.0))
        .stop_at(Color::WHITE, LineOffset::amount(200.0))
        .resolve(Size::new(400.0, 400.0))
        .expect("resolves");
        let jacobian = [[1.0, 0.0], [0.0, 1.0]];
        let mut worst = 0.0_f64;
        for (k, angle) in [3.0_f64, 17.0, 30.0, 45.0, 61.0, 80.0].iter().enumerate() {
            let (s, c) = angle.to_radians().sin_cos();
            // Across the circle by a share of a pixel.
            let r = 90.0 + (k as f64 * 0.13 - 0.3);
            let rel = [(r * c) as f32, (r * s) as f32];
            assert!(g.jumps_in_pixel(rel, jacobian), "{angle}°: the stop");
            assert!(g.takes_exact_path(rel, jacobian), "{angle}°: exact");
            let colour = g.pixel_local(rel, jacobian);
            // The white area, column by column: in the first quadrant the
            // part of `[y0, y1]` at or past the circle, `y ≥ √(90² − x²)`
            // (continuous in x: the midpoint rule converges as 1/n²).
            let (y0, y1) = (f64::from(rel[1]) - 0.5, f64::from(rel[1]) + 0.5);
            let n = 100_000;
            let mut white = 0.0_f64;
            for a in 0..n {
                let x = f64::from(rel[0]) + (f64::from(a) + 0.5) / f64::from(n) - 0.5;
                let edge = (8100.0 - x * x).max(0.0).sqrt();
                white += (y1 - edge.max(y0)).clamp(0.0, 1.0);
            }
            let truth = white / f64::from(n);
            // The colour is premultiplied white over black: each channel
            // is the white area (in this test's linear-light encoding).
            let got = f64::from(colour[1]);
            worst = worst.max((got - truth).abs());
            assert!(
                (got - truth).abs() < 2e-4,
                "{angle}°: {colour:?} against {truth}"
            );
        }
        eprintln!("radial hard stop vs f64 area: worst {worst:e}");
    }

    /// Takeover 37's located pixel (D89): the checker at 1.5×, device
    /// pixel (14, 47), lies wholly in the black wedge 270°–271°, its bottom
    /// edge on the 270° white/black ray. The affine model spread its angles
    /// 0.0045° past 270° into the white wedge (0.0012 of white, level 4 in
    /// linear storage); over its exact angles it is black.
    #[test]
    fn a_pixel_beside_a_ray_takes_none_of_the_other_wedge() {
        let g = checker();
        let inverse = 1.0 / 1.5;
        // The pixel's centre from the conic centre (48, 32) in box units.
        let rel = [(14.5 - 72.0) * inverse, (47.5 - 48.0) * inverse];
        let jacobian = [[inverse, 0.0], [0.0, inverse]];
        assert!(
            g.jumps_in_pixel(rel, jacobian),
            "the affine spread meets 270°"
        );
        let c = g.pixel_local(rel, jacobian);
        for (i, v) in c.iter().take(3).enumerate() {
            assert!(v.abs() < 1e-6, "channel {i}: {c:?}");
        }
        assert!((c[3] - 1.0).abs() < 1e-6, "{c:?}");
    }
}
