//! Gradients animated leaf by leaf: CSS Images 4 §7.4 under any curve
//! (design note R4.6–R4.10).
//!
//! [`Motion::to`](crate::Motion::to) and [`Motion::gradient`] animate a
//! [`Gradient`] the way the engine animates any structured value: every
//! number of its explicit form (§7.4) is a leaf with its own spring or
//! ease. Two gradients that §7.4 interpolates — the same function, the
//! same number of stops unless both repeat, the same interpolation method
//! (D2) — *correspond*, and the leaves of one retarget to the other's,
//! keeping their velocity. Repeating gradients correspond whatever their
//! stop counts: both lists are indexed through their common cycle (the
//! lcm of the counts), materialised as leaves. Gradients that do not
//! correspond cross-fade (§7.1): each is a *term* of the value, weighted
//! by a spring leaf of its own, the old terms' weights going to 0 and the
//! new one's rising from 0. A pair that fails only §7.4's third constraint
//! (a mix of lengths and percentages, D4) switches abruptly, once, on a
//! monotonic timeline (R4.8).
//!
//! What a handle reads is a [`GradientMix`]: the terms and their weights.
//! Each weight is its spring's value clamped to [0, 1] (cross-fade
//! percentages cannot leave 0–100%), the weights normalised over the terms.
//! Under a bouncy spring a weight can overshoot: the blend then holds still
//! (pinned at 0 or 1) while the spring is beyond the range, and moves back
//! into range as it returns. The spring itself is never clamped, and the
//! value is settled only when every spring is (R4.10).

use std::cmp::Ordering as CmpOrdering;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use iced_core::{Degrees, Size};

use super::color::{self, ColorSpace, Component, HueMethod, Interpolation, StopColor};
use super::{
    CircleSize, Corner, Direction, EllipseSize, Ending, Gradient, Item, LineOffset, MAX_ITEMS,
    Position, RadialShape, Shape,
};
use crate::structured::{Leaf, Leaves, Reader, Structure};
use crate::values::{LengthPercentage, Offset, PrefixValues};
use crate::{Anim, Curve, CurveKind, Easing, Motion, MotionKey, Target};

type LpState = <LengthPercentage as Structure>::State;

/// The most cross-fade terms a gradient value evaluates per pixel; past
/// it the oldest are frozen into one [`Snapshot`] (N3).
pub const MAX_TERMS: usize = 8;

/// Maximum distinct gradients an interrupted animation freezes for the
/// renderer. With 257 candidates, even the second lightest has at most
/// 1/256 of the weight (one 8-bit step of a unit-range channel).
const MAX_SNAPSHOT_GRADIENTS: usize = 256;

/// A leaving term whose displayed weight is below this — a quarter of an
/// 8-bit step of influence on any channel — is dropped (N3).
pub const PRUNE_WEIGHT: f32 = 0.25 / 255.0;

/// What an animated gradient shows: one gradient, or a cross-fade of
/// several (CSS `cross-fade()`, a per-pixel weighted average of the
/// premultiplied colours). The weights are positive and sum to 1.
#[derive(Debug, Clone, PartialEq)]
pub struct GradientMix {
    terms: Arc<[(f32, MixTerm)]>,
}

/// One term of a [`GradientMix`].
#[derive(Debug, Clone, PartialEq)]
pub enum MixTerm {
    /// A gradient.
    Gradient(Gradient),
    /// A cross-fade of gradients frozen when there were more than
    /// [`MAX_TERMS`]; a renderer rasterises it once.
    Snapshot(Snapshot),
}

/// Gradients frozen into one cross-fade term (N3): a renderer rasterises
/// it once, at the size it is first drawn, and rescales that raster
/// afterwards, so its cost per pixel no longer grows with its terms.
#[derive(Debug, Clone)]
pub struct Snapshot(Arc<SnapshotInner>);

#[derive(Debug)]
struct SnapshotInner {
    id: u64,
    terms: Vec<(f32, Gradient)>,
    /// Sampled difference between this snapshot and its uncompacted mix.
    error: Option<Box<ColorSamples>>,
}

/// Snapshots taken since the process started: diagnostics.
pub static SNAPSHOTS: AtomicU64 = AtomicU64::new(0);

impl Snapshot {
    fn new(terms: Vec<(f32, Gradient)>, error: Option<Box<ColorSamples>>) -> Self {
        let id = SNAPSHOTS.fetch_add(1, Ordering::Relaxed) + 1;
        Self(Arc::new(SnapshotInner { id, terms, error }))
    }

    /// Identifies the snapshot: a renderer's cache key.
    #[must_use]
    pub fn id(&self) -> u64 {
        self.0.id
    }

    /// Its gradients and their weights (summing to 1).
    #[must_use]
    pub fn terms(&self) -> &[(f32, Gradient)] {
        &self.0.terms
    }
}

impl Snapshot {
    /// Stands in for a body being replaced; never shown, never counted.
    fn placeholder() -> Self {
        Self(Arc::new(SnapshotInner {
            id: 0,
            terms: Vec::new(),
            error: None,
        }))
    }
}

impl PartialEq for Snapshot {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl GradientMix {
    /// One gradient, alone.
    #[must_use]
    pub fn single(gradient: Gradient) -> Self {
        Self {
            terms: Arc::from([(1.0, MixTerm::Gradient(gradient))]),
        }
    }

    /// A cross-fade of `terms`, their weights normalised to sum to 1;
    /// non-positive or non-finite weights are left out. A cross-fade with
    /// no weight left is empty and paints nothing.
    #[must_use]
    pub fn new(terms: impl IntoIterator<Item = (f32, Gradient)>) -> Self {
        Self::with_terms(
            terms
                .into_iter()
                .map(|(weight, gradient)| (weight, MixTerm::Gradient(gradient))),
        )
    }

    /// [`new`](Self::new) over terms that may be snapshots.
    #[must_use]
    pub fn with_terms(terms: impl IntoIterator<Item = (f32, MixTerm)>) -> Self {
        let mut terms: Vec<(f32, MixTerm)> = terms
            .into_iter()
            .filter(|(weight, _)| weight.is_finite() && *weight > 0.0)
            .collect();
        normalise(&mut terms);
        Self {
            terms: terms.into(),
        }
    }

    /// `terms` frozen into one [`Snapshot`], as a mix bounds itself past
    /// [`MAX_TERMS`]: what renderers draw from a raster.
    #[must_use]
    pub fn frozen(terms: impl IntoIterator<Item = (f32, Gradient)>) -> Self {
        let mix = Self::new(terms);
        let terms = mix
            .terms
            .iter()
            .filter_map(|(weight, term)| match term {
                MixTerm::Gradient(gradient) => Some((*weight, gradient.clone())),
                MixTerm::Snapshot(_) => None,
            })
            .collect();
        Self {
            terms: Arc::from([(1.0, MixTerm::Snapshot(Snapshot::new(terms, None)))]),
        }
    }

    /// Its terms and their weights.
    #[must_use]
    pub fn terms(&self) -> &[(f32, MixTerm)] {
        &self.terms
    }

    /// The gradient, when there is only one.
    #[must_use]
    pub fn as_single(&self) -> Option<&Gradient> {
        match &*self.terms {
            [(_, MixTerm::Gradient(gradient))] => Some(gradient),
            _ => None,
        }
    }
}

/// Scales finite positive `weights` to sum to 1, overflow-safe: summed
/// in `f64` (eight `f32::MAX` terms fit), each then divided there. Weights
/// that are not finite and positive become 0; none left leaves them all 0.
pub fn normalise<T>(terms: &mut [(f32, T)]) {
    let usable = |w: f32| w.is_finite() && w > 0.0;
    let total: f64 = terms
        .iter()
        .filter(|(w, _)| usable(*w))
        .map(|(w, _)| f64::from(*w))
        .sum();
    for (weight, _) in terms {
        *weight = if usable(*weight) && total > 0.0 {
            (f64::from(*weight) / total) as f32
        } else {
            0.0
        };
    }
}

impl From<Gradient> for GradientMix {
    fn from(gradient: Gradient) -> Self {
        Self::single(gradient)
    }
}

impl From<Gradient> for Anim<GradientMix> {
    /// A gradient that never moves.
    fn from(gradient: Gradient) -> Self {
        Self::constant(GradientMix::single(gradient))
    }
}

impl From<GradientMix> for Anim<GradientMix> {
    fn from(mix: GradientMix) -> Self {
        Self::constant(mix)
    }
}

impl From<Anim<Gradient>> for Anim<GradientMix> {
    fn from(gradient: Anim<Gradient>) -> Self {
        gradient.map(GradientMix::single)
    }
}

/// How [`Motion::gradient`] animates.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct GradientAnimation {
    /// The gradient box, when known: keywords whose geometry depends on it
    /// (`to <corner>`, radial size keywords, a circle's percentage radius)
    /// then convert to explicit lengths (§7.4) and interpolate. Without
    /// it, two such keywords that differ cross-fade instead.
    pub reference: Option<Size>,
    /// The space stop colours move through.
    pub stops: StopAnimation,
    /// How a discrete change (§7.4's abrupt switch) is timed.
    pub discrete: Discrete,
}

/// The space a stop's colour moves through from one gradient to the next.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum StopAnimation {
    /// CSS `<color>` interpolation's default (Color 4 §13.3): Oklab, or
    /// gamma-encoded sRGB when both colours are legacy. Rectangular: no
    /// hue route. The gradient's own method governs its colour line, not
    /// this (R4.7).
    #[default]
    Default,
    /// Another space (an extension of CSS). A polar one gives hue leaves, unwrapped on
    /// each retarget against their current position by the hue method;
    /// under a bouncy spring the hue need not move monotonically.
    In(Interpolation),
}

/// How a discrete change — §7.4's abrupt switch at 50% for a mix of
/// lengths and percentages — is timed.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Discrete {
    /// Under a spring: a linear timeline over the spring's perceptual
    /// duration (plus its delay), switching once at its middle. Under an
    /// ease: CSS's rule on the curve's own progress (≥ 0.5), which an
    /// overshooting easing can cross more than once.
    #[default]
    Default,
    /// A timeline of `duration` with `easing`, switching once, at the first
    /// instant `easing` reaches 0.5 (found once, when it starts).
    Timeline {
        /// How long the timeline runs.
        duration: Duration,
        /// Its easing.
        easing: Easing,
    },
    /// The switch follows a progress under the caller's curve itself
    /// (≥ 0.5): a pure threshold, which switches again each time an
    /// overshooting spring crosses back.
    SpringThreshold,
}

impl Motion {
    /// Animates a gradient toward `target` under `curve`, leaf by leaf;
    /// see the [module](super::motion). [`to`](Self::to) is this with
    /// [`GradientAnimation::default`].
    #[must_use = "the handle is what a widget reads; discarding it leaves a track nothing binds"]
    pub fn gradient(
        &self,
        key: MotionKey,
        curve: Curve,
        target: Gradient,
        options: GradientAnimation,
    ) -> Anim<GradientMix> {
        self.structured(
            key,
            curve,
            Animated {
                gradient: target,
                options,
            },
        )
        .0
    }
}

impl Target for Gradient {
    type Output = GradientMix;

    fn animate(self, motion: &Motion, key: MotionKey, curve: Curve) -> Anim<GradientMix> {
        motion.gradient(key, curve, self, GradientAnimation::default())
    }
}

/// A gradient and how it animates: what the structured engine holds as
/// the target.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Animated {
    pub(crate) gradient: Gradient,
    pub(crate) options: GradientAnimation,
}

// ---- the explicit form (§7.4) ----------------------------------------

#[derive(Debug, Clone, PartialEq)]
enum Geometry {
    /// An angle, and whether it came from a `to <side>` keyword.
    Linear {
        angle: f32,
        keyword: bool,
    },
    /// `to <corner>` with no box to convert it.
    Corner(Corner),
    Radial {
        center: Position,
        size: RadialSize,
    },
    Conic {
        from: f32,
        center: Position,
    },
}

#[derive(Debug, Clone, PartialEq)]
enum RadialSize {
    Radii(LengthPercentage, LengthPercentage, bool),
    /// A size that needs the box to be lengths, and no box.
    Fixed(Ending),
}

/// Which gradients correspond (§7.4, D2): what must be equal.
#[derive(Debug, Clone, PartialEq)]
struct Family {
    kind: u8,
    repeating: bool,
    method: (ColorSpace, HueMethod),
    /// The stop count, for a non-repeating gradient.
    count: Option<usize>,
    /// A keyword kept as a keyword: equal on both ends, or no
    /// correspondence.
    fixed: Option<Fixed>,
}

#[derive(Debug, Clone, PartialEq)]
enum Fixed {
    Corner(Corner),
    Ending(Ending),
}

#[derive(Debug, Clone)]
struct Explicit {
    prefix: Option<PrefixForm>,
    family: Family,
    geometry: Geometry,
    colors: Vec<StopColor>,
    /// Empty for D4: these positions are always read as authored.
    positions: Vec<LengthPercentage>,
    /// One per interval: the hint, or the interval's midpoint.
    hints: Vec<LengthPercentage>,
    authored_hints: Vec<bool>,
    /// (some position px-only, some %-only, some both): D4.
    units: (bool, bool, bool),
}

fn family_of(gradient: &Gradient, geometry: &Geometry, count: usize) -> Family {
    let kind = match gradient.shape() {
        Shape::Linear(_) => 0,
        Shape::Radial(_) => 1,
        Shape::Conic { .. } => 2,
    };
    let fixed = match geometry {
        Geometry::Corner(corner) => Some(Fixed::Corner(*corner)),
        Geometry::Radial {
            size: RadialSize::Fixed(ending),
            ..
        } => Some(Fixed::Ending(ending.clone())),
        _ => None,
    };
    Family {
        kind,
        repeating: gradient.repeating(),
        method: gradient.used_interpolation(),
        count: (!gradient.repeating()).then_some(count),
        fixed,
    }
}

#[derive(Debug, Clone)]
struct PrefixForm {
    /// Which stops and hints supplied the operands, so each authored
    /// value retargets by its position in the original gradient.
    layout: Vec<(bool, bool)>,
    values: Arc<PrefixValues>,
}

/// Stop colours, stop positions, hints, and D4's units
/// (px-only, %-only, both).
type ExplicitStops = (
    Vec<StopColor>,
    Vec<LengthPercentage>,
    Vec<LengthPercentage>,
    Vec<bool>,
    Option<PrefixForm>,
    (bool, bool, bool),
);

/// The explicit stop list (§7.4): every position filled as the fix-up
/// spaces omitted ones between their authored neighbours, and a hint per
/// interval (its midpoint where none is authored); with D4's units.
fn explicit_stops(gradient: &Gradient) -> ExplicitStops {
    let mut positions: Vec<Option<LengthPercentage>> = Vec::new();
    let mut colors = Vec::new();
    let mut authored_hints: Vec<Option<LengthPercentage>> = Vec::new();
    let mut units = (false, false, false);
    for item in gradient.items() {
        match item {
            Item::Stop { color, at } => {
                if let Some(LineOffset(at)) = at {
                    match (at.has_length(), at.has_percentage()) {
                        (true, true) => units.2 = true,
                        (true, false) => units.0 = true,
                        (false, true) => units.1 = true,
                        (false, false) => {}
                    }
                }
                if !positions.is_empty() {
                    authored_hints.resize(positions.len(), None);
                }
                positions.push(at.as_ref().map(|at| at.0.clone()));
                colors.push(*color);
            }
            Item::Hint(LineOffset(at)) => {
                if !positions.is_empty() {
                    authored_hints.resize(positions.len() - 1, None);
                    authored_hints.push(Some(at.clone()));
                }
            }
        }
    }
    // A list that already mixes units switches discretely to every other
    // gradient. Its placement never moves, even when a change of animation
    // options moves geometry or colour. Leave the CSS fix-up to the
    // ordinary resolver at the actual box size. Expanding every prefix max
    // here would duplicate its operands in every later stop and midpoint.
    if mixes_units(units, units)
        && positions
            .iter()
            .chain(&authored_hints)
            .flatten()
            .all(LengthPercentage::is_finite)
    {
        return (colors, Vec::new(), Vec::new(), Vec::new(), None, units);
    }
    authored_hints.truncate(positions.len().saturating_sub(1));
    let authored = authored_hints.iter().map(Option::is_some).collect();
    let (positions, hints, prefix) = fix_up_positions(positions, authored_hints);
    (colors, positions, hints, authored, prefix, units)
}

/// §3.5.3 in symbolic lengths for the positions that can interpolate.
fn fix_up_positions(
    mut positions: Vec<Option<LengthPercentage>>,
    mut authored_hints: Vec<Option<LengthPercentage>>,
) -> (
    Vec<LengthPercentage>,
    Vec<LengthPercentage>,
    Option<PrefixForm>,
) {
    let count = positions.len();
    let mut prefix = None;
    if count > 0 {
        if positions[0].is_none() {
            positions[0] = Some(LengthPercentage::ZERO);
        }
        if positions[count - 1].is_none() {
            positions[count - 1] = Some(LengthPercentage::fraction(1.0));
        }
        // The fix-up's order (Images 4 §3.5.3): first every position — a
        // stop's or a hint's — no smaller than any before it, then the
        // omitted ones spaced between those.
        // Short maxima can interpolate directly. Otherwise share the
        // entire sequence: one authored operand moves once, however many
        // later stops or hints its prefix maximum can affect.
        let layout = positions.iter().enumerate().map(|(i, at)| {
            (
                at.is_some(),
                authored_hints.get(i).is_some_and(Option::is_some),
            )
        });
        let authored = positions.iter().enumerate().flat_map(|(i, at)| {
            at.iter()
                .chain(authored_hints.get(i).and_then(Option::as_ref))
                .cloned()
        });
        let mut largest = PositionMax::default();
        let mut fixed = Vec::new();
        for at in authored.clone() {
            if at.small_position() {
                fixed.push(largest.include(at));
                if largest.candidates.len() <= 2 {
                    continue;
                }
            }
            let values = PrefixValues::bound(authored.collect());
            fixed = (0..values.operands.len())
                .map(|i| values.maximum(i))
                .collect();
            prefix = Some(PrefixForm {
                layout: layout.collect(),
                values,
            });
            break;
        }
        let mut fixed = fixed.into_iter();
        for (i, slot) in positions.iter_mut().enumerate() {
            if slot.is_some() {
                *slot = fixed.next();
            }
            if let Some(Some(hint)) = authored_hints.get_mut(i) {
                *hint = fixed.next().expect("a fixed position per specified item");
            }
        }
        let mut index = 1;
        while index < count {
            if positions[index].is_some() {
                index += 1;
                continue;
            }
            let start = index;
            let from = authored_hints[start - 1]
                .as_ref()
                .or(positions[start - 1].as_ref())
                .expect("a positioned stop or hint precedes the run")
                .clone();
            let to = loop {
                index += 1;
                if let Some(anchor) = authored_hints[index - 1]
                    .as_ref()
                    .or(positions[index].as_ref())
                {
                    break anchor.clone();
                }
            };
            let intervals = (index - start + 1) as f32;
            for (j, slot) in positions[start..index].iter_mut().enumerate() {
                let share = (j + 1) as f32 / intervals;
                *slot = Some(crate::transform::Interpolate::interpolate(
                    &from, &to, share,
                ));
            }
        }
    }
    let positions: Vec<LengthPercentage> = positions
        .into_iter()
        .map(Option::unwrap_or_default)
        .collect();
    authored_hints.resize(count.saturating_sub(1), None);
    let hints = authored_hints
        .into_iter()
        .enumerate()
        .map(|(i, hint)| {
            hint.unwrap_or_else(|| {
                crate::transform::Interpolate::interpolate(&positions[i], &positions[i + 1], 0.5)
            })
        })
        .collect();
    (positions, hints, prefix)
}

/// The prefix maximum over nonnegative line lengths. In particular, a list
/// of percentages with pixel hints needs at most the greatest of each unit.
#[derive(Default)]
struct PositionMax {
    candidates: Vec<(LengthPercentage, Option<Offset>)>,
}

impl PositionMax {
    fn include(&mut self, at: LengthPercentage) -> LengthPercentage {
        let offset = at.ordering_offset();
        if let Some(new) = offset {
            if self.candidates.iter().any(|(_, old)| {
                old.and_then(|old| old.cmp_on_line(new))
                    .is_some_and(CmpOrdering::is_gt)
            }) {
                return self.value();
            }
            self.candidates.retain(|(_, old)| {
                !old.and_then(|old| old.cmp_on_line(new))
                    .is_some_and(CmpOrdering::is_le)
            });
            // Pair the same units across retargets even when a different
            // stop or hint supplied the largest operand in that unit.
            let index = self
                .candidates
                .partition_point(|(_, old)| old.is_some_and(|old| old.fraction < new.fraction));
            self.candidates.insert(index, (at, offset));
        } else {
            self.candidates.push((at, offset));
        }
        self.value()
    }

    fn value(&self) -> LengthPercentage {
        match &self.candidates[..] {
            [(only, _)] => only.clone(),
            many => LengthPercentage::max(many.iter().map(|(value, _)| value.clone())),
        }
    }
}

fn explicit(gradient: &Gradient, reference: Option<Size>) -> Explicit {
    let (colors, positions, hints, authored, prefix, units) = explicit_stops(gradient);
    let geometry = match gradient.shape() {
        Shape::Linear(direction) => match direction {
            Direction::Angle(angle) => Geometry::Linear {
                angle: angle.0,
                keyword: false,
            },
            Direction::To(_) => Geometry::Linear {
                angle: super::resolve::linear_angle(*direction, Size::ZERO) as f32,
                keyword: true,
            },
            Direction::ToCorner(corner) => match reference {
                Some(size) => Geometry::Linear {
                    angle: super::resolve::linear_angle(*direction, size) as f32,
                    keyword: true,
                },
                None => Geometry::Corner(*corner),
            },
        },
        Shape::Radial(shape) => Geometry::Radial {
            center: shape.center().clone(),
            size: radial_size(shape, reference),
        },
        Shape::Conic { from, center } => Geometry::Conic {
            from: from.0,
            center: center.clone(),
        },
    };
    Explicit {
        prefix,
        family: family_of(gradient, &geometry, colors.len()),
        geometry,
        colors,
        positions,
        hints,
        authored_hints: authored,
        units,
    }
}

/// §7.4: a radial size as two lengths, a circle as an ellipse; with no
/// box, only what needs none.
fn radial_size(shape: &RadialShape, reference: Option<Size>) -> RadialSize {
    match shape.ending() {
        Ending::Ellipse(EllipseSize::Radii(x, y)) => RadialSize::Radii(x.clone(), y.clone(), false),
        Ending::Circle(CircleSize::Radius(r)) if !r.has_percentage() => {
            RadialSize::Radii(r.clone(), r.clone(), true)
        }
        ending => match reference {
            Some(size) => {
                let centre = [
                    f64::from(shape.center().x.resolve(size.width)),
                    f64::from(shape.center().y.resolve(size.height)),
                ];
                match super::resolve::radii(ending, centre, size) {
                    // Radii past `f32` (a box or centre near its edge)
                    // stay a keyword: not representable as lengths.
                    Ok((rx, ry, circle)) if (rx as f32).is_finite() && (ry as f32).is_finite() => {
                        RadialSize::Radii(
                            LengthPercentage::px(rx as f32),
                            LengthPercentage::px(ry as f32),
                            circle,
                        )
                    }
                    _ => RadialSize::Fixed(ending.clone()),
                }
            }
            None => RadialSize::Fixed(ending.clone()),
        },
    }
}

/// §7.4's third constraint, over both lists (D4): a position with both a
/// length and a percentage, or lengths on one and percentages on another.
fn mixes_units(a: (bool, bool, bool), b: (bool, bool, bool)) -> bool {
    let px = a.0 || b.0;
    let pct = a.1 || b.1;
    a.2 || b.2 || (px && pct)
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// A length's displayed value.
fn now(leaves: &Leaves<'_>, state: &LpState) -> LengthPercentage {
    LengthPercentage::read(state, &Live_Now(leaves))
}

/// Stop positions and a hint per interval.
type StopList = (Vec<LengthPercentage>, Vec<LengthPercentage>);

/// The stop list of a repeating `explicit` form indexed through `count`
/// stops: stop k is stop k mod n shifted by ⌊k/n⌋ periods (§7.4).
///
/// `None` when that list is not representable: the period, or a position
/// it shifts, past `f32` (each formed in `f64` and rounded once, so only
/// a value itself past `f32` counts). A period past `f32` draws as not
/// repeating (`resolve`), and such a cycle has no copies to show.
fn cycle(form: &Explicit, count: usize) -> Option<StopList> {
    let n = form.colors.len();
    if n == 0 || count == n {
        return Some((form.positions.clone(), form.hints.clone()));
    }
    let period = form.positions[n - 1].clone() - form.positions[0].clone();
    if !period.is_finite() {
        return None;
    }
    let shifted = |value: &LengthPercentage, turns: f32| {
        if turns == 0.0 {
            value.clone()
        } else {
            value.shifted(&period, turns)
        }
    };
    let stops: Vec<_> = (0..count)
        .map(|k| shifted(&form.positions[k % n], (k / n) as f32))
        .collect();
    let hints: Vec<_> = (0..count.saturating_sub(1))
        .map(|k| {
            let i = k % n;
            if i + 1 < n {
                shifted(&form.hints[i], (k / n) as f32)
            } else {
                crate::transform::Interpolate::interpolate(&stops[k], &stops[k + 1], 0.5)
            }
        })
        .collect();
    let finite = stops.iter().all(LengthPercentage::is_finite)
        && hints.iter().all(LengthPercentage::is_finite);
    finite.then_some((stops, hints))
}

// ---- colour leaves ---------------------------------------------------

/// The space a stop's colour leaves are in, and its hue method when it is
/// polar (opt-in).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct LeafSpace {
    pub(crate) space: ColorSpace,
    hue: Option<HueMethod>,
    /// Read back as a legacy colour (both ends legacy, sRGB).
    legacy: bool,
}

pub(crate) fn leaf_space(stops: StopAnimation, a_legacy: bool, b_legacy: bool) -> LeafSpace {
    match stops {
        StopAnimation::Default | StopAnimation::In(Interpolation::Default) => {
            if a_legacy && b_legacy {
                LeafSpace {
                    space: ColorSpace::Srgb,
                    hue: None,
                    legacy: true,
                }
            } else {
                LeafSpace {
                    space: ColorSpace::Oklab,
                    hue: None,
                    legacy: false,
                }
            }
        }
        StopAnimation::In(Interpolation::Rectangular(space)) => LeafSpace {
            space: space.into(),
            hue: None,
            legacy: false,
        },
        StopAnimation::In(Interpolation::Polar(space, method)) => LeafSpace {
            space: space.into(),
            hue: Some(method),
            legacy: false,
        },
    }
}

/// Color 4's ε below which a hue is powerless (§9.5 and the polar spaces').
fn powerless(space: ColorSpace, c: [f64; 3]) -> bool {
    match space {
        ColorSpace::Oklch => c[1] <= 0.000_004,
        ColorSpace::Lch => c[1] <= 0.0015,
        ColorSpace::Hsl => c[1] <= 1e-5,
        ColorSpace::Hwb => c[1] + c[2] >= 1.0,
        _ => false,
    }
}

/// `color` in `space`, components and alpha, missing as `None`.
pub(crate) fn components(color: &StopColor, space: ColorSpace) -> ([Option<f64>; 3], Option<f64>) {
    let converted = color::convert(color, space);
    (converted.components, converted.alpha)
}

/// Premultiplied leaves from plain components (the hue, if any, is not
/// premultiplied).
pub(crate) fn premultiply(space: ColorSpace, c: [f64; 3], alpha: f64) -> [f32; 4] {
    let hue = color::hue_index(space);
    let mut out = [0.0_f32; 4];
    for i in 0..3 {
        out[i] = if Some(i) == hue { c[i] } else { c[i] * alpha } as f32;
    }
    out[3] = alpha as f32;
    out
}

pub(crate) fn unpremultiply(space: ColorSpace, leaves: [f32; 4]) -> ([f64; 3], f64) {
    let hue = color::hue_index(space);
    let alpha = f64::from(leaves[3]);
    let mut c = [0.0; 3];
    for i in 0..3 {
        let v = f64::from(leaves[i]);
        c[i] = if Some(i) == hue || alpha == 0.0 {
            if Some(i) == hue { v } else { 0.0 }
        } else {
            v / alpha
        };
    }
    (c, alpha)
}

/// Converts premultiplied leaves between spaces (rectangular).
fn convert_leaves(from: ColorSpace, to: ColorSpace, leaves: [f32; 4]) -> [f32; 4] {
    if from == to {
        return leaves;
    }
    let (c, alpha) = unpremultiply(from, leaves);
    let converted = color::from_xyz(to, color::to_xyz(from, c));
    premultiply(to, converted, alpha)
}

fn color_of(space: LeafSpace, leaves: [f32; 4]) -> StopColor {
    let (c, alpha) = unpremultiply(space.space, leaves);
    let used = |v: f64| Component::Value(v as f32);
    let comps = [used(c[0]), used(c[1]), used(c[2])];
    let alpha = Component::Value((alpha as f32).clamp(0.0, 1.0));
    let made = if space.legacy {
        StopColor::legacy(space.space, comps, alpha)
    } else {
        StopColor::new(space.space, comps, alpha)
    };
    made.unwrap_or_else(|_| StopColor::from(iced_core::Color::TRANSPARENT))
}

// ---- the state -------------------------------------------------------

#[derive(Debug, Clone)]
pub(crate) struct MixState {
    terms: Vec<Term>,
    sampling_state: u64,
}

#[derive(Debug, Clone)]
struct Term {
    weight: Leaf,
    body: Body,
}

// A live term is the common case; boxing it would cost every read a
// pointer chase to save memory on the rare switch.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone)]
enum Body {
    Live(Live),
    Switch(Box<Switch>),
    Snapshot(Snapshot),
    /// A gradient whose leaves are not representable (a stop colour past
    /// `f32` in its leaf space, say): held whole and shown exactly as
    /// authored; it moves only by cross-fading.
    Whole(Gradient),
}

/// §7.4's abrupt switch, pending: `shown` until the timeline reaches its
/// threshold, then `next`.
#[derive(Debug, Clone)]
struct Switch {
    shown: Gradient,
    /// Keeps frames coming, and, with no instant, is what switches.
    timeline: Leaf,
    threshold: f32,
    /// The engine-clock instant of the switch (nanoseconds), computed
    /// once: a timeline switch does not depend on frame sampling.
    at: Option<u64>,
    next: Live,
}

impl Switch {
    fn switched(&self, value: f32, clock: u64) -> bool {
        match self.at {
            Some(at) => clock >= at,
            None => value >= self.threshold,
        }
    }
}

#[derive(Debug, Clone)]
enum GeometryState {
    Linear {
        angle: Leaf,
        keyword: bool,
    },
    Corner(Corner),
    Radial {
        x: LpState,
        y: LpState,
        size: SizeState,
    },
    Conic {
        from: Leaf,
        x: LpState,
        y: LpState,
    },
}

#[derive(Debug, Clone)]
enum SizeState {
    // The third leaf is 1 at a circle and 0 at an ellipse. Mixed shapes
    // interpolate both axes, preserving each endpoint's zero-radius field
    // even on a reversing timeline.
    Radii(LpState, LpState, Leaf),
    Fixed(Ending),
}

#[derive(Debug, Clone)]
struct StopColorState {
    color: [Leaf; 4],
    space: LeafSpace,
}

/// An authored hint on its way to an implicit midpoint still needs an
/// item until the hint and its bounding stops reach their declarations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HintItem {
    Implicit,
    Authored,
    Departing,
}

/// Tracks for the authored inputs of one shared prefix table. All the
/// stops using it read the same positions and velocities at a given frame.
#[derive(Debug, Clone)]
struct MovingPrefix {
    form: PrefixForm,
    operands: Vec<LpState>,
}

impl MovingPrefix {
    fn rest(form: &PrefixForm, leaves: &mut Leaves<'_>) -> Self {
        Self {
            form: form.clone(),
            operands: form
                .values
                .operands
                .iter()
                .map(|at| at.rest(leaves))
                .collect(),
        }
    }

    fn collect(&self, out: &mut Vec<Leaf>) {
        for at in &self.operands {
            at.collect(out);
        }
    }
}

/// One family of corresponding gradients, leaf by leaf.
#[derive(Debug, Clone)]
struct Live {
    /// The last gradient it was pointed at, as authored: what it shows
    /// when every leaf reaches its declaration.
    target: Gradient,
    units: (bool, bool, bool),
    family: Family,
    geometry: GeometryState,
    stops: Vec<StopColorState>,
    /// Empty for discrete placement, which stays in `target.items`.
    positions: Vec<LpState>,
    hints: Vec<LpState>,
    prefixes: Vec<MovingPrefix>,
    hint_items: Vec<HintItem>,
    options: GradientAnimation,
}

/// The timeline of a discrete switch and the progress it switches at.
/// The timeline of a discrete switch, the progress it switches at, and,
/// for a monotonic timeline, how long after its start it switches.
pub(crate) fn timeline(curve: Curve, discrete: Discrete) -> (Curve, f32, Option<Duration>) {
    match (discrete, curve.kind()) {
        (Discrete::SpringThreshold, _) | (Discrete::Default, CurveKind::Ease { .. }) => {
            (curve.once(), 0.5, None)
        }
        (Discrete::Default, CurveKind::Spring(params)) => (
            Curve::ease(Easing::Linear, params.duration()).delayed(curve.delay()),
            0.5,
            Some(curve.delay() + params.duration() / 2),
        ),
        (Discrete::Timeline { duration, easing }, _) => {
            let half = first_half(easing);
            (
                Curve::ease(Easing::Linear, duration).delayed(curve.delay()),
                half,
                Some(curve.delay() + duration.mul_f64(f64::from(half))),
            )
        }
    }
}

pub(crate) fn instant(clock: u64, after: Option<Duration>) -> Option<u64> {
    after.map(|after| clock.saturating_add(u64::try_from(after.as_nanos()).unwrap_or(u64::MAX)))
}

/// The first progress at which `easing` reaches 0.5: a scan, then
/// bisection, once.
fn first_half(easing: Easing) -> f32 {
    const STEPS: u32 = 4096;
    let mut previous = 0.0;
    for step in 0..=STEPS {
        let p = step as f32 / STEPS as f32;
        if easing.value(p) >= 0.5 {
            let (mut low, mut high) = (previous, p);
            for _ in 0..32 {
                let mid = f32::midpoint(low, high);
                if easing.value(mid) >= 0.5 {
                    high = mid;
                } else {
                    low = mid;
                }
            }
            return high;
        }
        previous = p;
    }
    1.0
}

/// `form` as a term: [`Live`] when its leaves are representable,
/// otherwise [`Body::Whole`].
fn body_of(
    form: &Explicit,
    target: &Gradient,
    options: GradientAnimation,
    leaves: &mut Leaves<'_>,
) -> Body {
    match Live::rest(form, target, options, leaves) {
        Some(live) => Body::Live(live),
        None => Body::Whole(target.clone()),
    }
}

impl Live {
    /// `form` at rest, leaf by leaf; `None`, no leaf made, when a leaf is
    /// not representable: a number of the form not finite, or a stop's
    /// colour past `f32` in its leaf space.
    fn rest(
        form: &Explicit,
        target: &Gradient,
        options: GradientAnimation,
        leaves: &mut Leaves<'_>,
    ) -> Option<Self> {
        let colors: Vec<(LeafSpace, [f32; 4])> = form
            .colors
            .iter()
            .map(|color| {
                let space = leaf_space(options.stops, color.is_legacy(), color.is_legacy());
                let (c, alpha) = components(color, space.space);
                let values = premultiply(
                    space.space,
                    c.map(|v| v.unwrap_or(0.0)),
                    alpha.unwrap_or(0.0),
                );
                (space, values)
            })
            .collect();
        let geometry_finite = match &form.geometry {
            Geometry::Linear { angle, .. } => angle.is_finite(),
            Geometry::Corner(_) => true,
            Geometry::Radial { center, size } => {
                center.x.is_finite()
                    && center.y.is_finite()
                    && match size {
                        RadialSize::Radii(x, y, _) => x.is_finite() && y.is_finite(),
                        RadialSize::Fixed(_) => true,
                    }
            }
            Geometry::Conic { from, center } => {
                from.is_finite() && center.x.is_finite() && center.y.is_finite()
            }
        };
        let representable = geometry_finite
            && form.positions.iter().all(LengthPercentage::is_finite)
            && form.hints.iter().all(LengthPercentage::is_finite)
            && colors
                .iter()
                .all(|(_, values)| values.iter().all(|v| v.is_finite()));
        if !representable {
            return None;
        }
        let geometry = match &form.geometry {
            Geometry::Linear { angle, keyword } => GeometryState::Linear {
                angle: leaves.rest(*angle),
                keyword: *keyword,
            },
            Geometry::Corner(corner) => GeometryState::Corner(*corner),
            Geometry::Radial { center, size } => GeometryState::Radial {
                x: center.x.rest(leaves),
                y: center.y.rest(leaves),
                size: match size {
                    RadialSize::Radii(x, y, circle) => SizeState::Radii(
                        x.rest(leaves),
                        y.rest(leaves),
                        leaves.rest(f32::from(*circle)),
                    ),
                    RadialSize::Fixed(ending) => SizeState::Fixed(ending.clone()),
                },
            },
            Geometry::Conic { from, center } => GeometryState::Conic {
                from: leaves.rest(*from),
                x: center.x.rest(leaves),
                y: center.y.rest(leaves),
            },
        };
        let stops = colors
            .into_iter()
            .map(|(space, values)| StopColorState {
                color: values.map(|v| leaves.rest(v)),
                space,
            })
            .collect();
        Some(Self {
            target: target.clone(),
            units: form.units,
            family: form.family.clone(),
            geometry,
            stops,
            positions: form.positions.iter().map(|at| at.rest(leaves)).collect(),
            hints: form.hints.iter().map(|hint| hint.rest(leaves)).collect(),
            prefixes: form
                .prefix
                .iter()
                .map(|prefix| MovingPrefix::rest(prefix, leaves))
                .collect(),
            hint_items: form
                .authored_hints
                .iter()
                .map(|&authored| {
                    if authored {
                        HintItem::Authored
                    } else {
                        HintItem::Implicit
                    }
                })
                .collect(),
            options,
        })
    }

    fn release(self, leaves: &mut Leaves<'_>) {
        for leaf in self.leaves() {
            leaves.release(leaf);
        }
    }

    /// Every leaf it holds (the LP states' included).
    /// Every length's retired expression nodes (coefficient at rest at
    /// exactly 0) go, as a length animated alone prunes them: geometry,
    /// stop positions and hints alike.
    fn prune_expressions(&mut self, leaves: &mut Leaves<'_>) {
        let prune = |state: &mut LpState, leaves: &mut Leaves<'_>| {
            <LengthPercentage as Structure>::prune(state, leaves);
        };
        match &mut self.geometry {
            GeometryState::Linear { .. } | GeometryState::Corner(_) => {}
            GeometryState::Radial { x, y, size } => {
                prune(x, leaves);
                prune(y, leaves);
                if let SizeState::Radii(a, b, _) = size {
                    prune(a, leaves);
                    prune(b, leaves);
                }
            }
            GeometryState::Conic { x, y, .. } => {
                prune(x, leaves);
                prune(y, leaves);
            }
        }
        for at in &mut self.positions {
            prune(at, leaves);
        }
        for hint in &mut self.hints {
            prune(hint, leaves);
        }
        self.prefixes.retain_mut(|prefix| {
            if self
                .positions
                .iter()
                .chain(&self.hints)
                .any(|at| at.last_prefix_operand(&prefix.form.values).is_some())
            {
                for at in &mut prefix.operands {
                    prune(at, leaves);
                }
                true
            } else {
                for at in prefix.operands.drain(..) {
                    at.release(leaves);
                }
                false
            }
        });
    }

    fn leaves(&self) -> Vec<Leaf> {
        let mut out = Vec::new();
        let lp = |state: &LpState, out: &mut Vec<Leaf>| state.collect(out);
        match &self.geometry {
            GeometryState::Linear { angle, .. } => out.push(*angle),
            GeometryState::Corner(_) => {}
            GeometryState::Radial { x, y, size } => {
                lp(x, &mut out);
                lp(y, &mut out);
                if let SizeState::Radii(a, b, circle) = size {
                    out.push(*circle);
                    lp(a, &mut out);
                    lp(b, &mut out);
                }
            }
            GeometryState::Conic { from, x, y } => {
                out.push(*from);
                lp(x, &mut out);
                lp(y, &mut out);
            }
        }
        for at in &self.positions {
            lp(at, &mut out);
        }
        for stop in &self.stops {
            out.extend(stop.color);
        }
        for hint in &self.hints {
            lp(hint, &mut out);
        }
        for prefix in &self.prefixes {
            prefix.collect(&mut out);
        }
        out
    }

    /// Whether `form` corresponds (§7.4, D2), and is reachable from here.
    fn corresponds(&self, form: &Explicit) -> bool {
        let (a, b) = (&self.family, &form.family);
        if a.kind != b.kind
            || a.repeating != b.repeating
            || a.method != b.method
            || a.count != b.count
        {
            return false;
        }
        if a.fixed != b.fixed {
            return false;
        }
        if a.repeating {
            let (n, m) = (self.stops.len(), form.colors.len());
            if n == 0 || m == 0 {
                return n == m;
            }
            if n / gcd(n, m) > MAX_ITEMS / m {
                return false;
            }
        }
        true
    }

    /// Materialises `count` stops of a repeating state (a multiple of its
    /// own): stop k becomes stop k mod n shifted by ⌊k/n⌋ periods, at the
    /// displayed position with the velocity the copy implies.
    ///
    /// `false`, the state unchanged, when that is not representable: the
    /// displayed period, a copy's position (or a hint's), or a velocity
    /// the copy implies, past `f32` — each formed in `f64` and rounded
    /// once. Nothing is published before it is all checked: the leaves
    /// made for the copies go again.
    #[must_use]
    fn expand(&mut self, count: usize, hint_items: &[HintItem], leaves: &mut Leaves<'_>) -> bool {
        let n = self.stops.len();
        if n == 0 {
            return true;
        }
        // A newly authored hint starts at the displayed midpoint and takes
        // its velocity. During a retarget, an independently animated
        // midpoint track need not equal the mean of the two moving stops.
        let use_midpoint = |k: usize| {
            (count > n || hint_items[k] == HintItem::Authored)
                && self
                    .hint_items
                    .get(k % n)
                    .is_none_or(|&item| item == HintItem::Implicit)
        };
        if count == n && !(0..hint_items.len()).any(use_midpoint) {
            return true;
        }
        let period = if count > n {
            now(leaves, &self.positions[n - 1]) - now(leaves, &self.positions[0])
        } else {
            LengthPercentage::ZERO
        };
        if !period.is_finite() {
            return false;
        }
        // Copies made so far, released if one is not representable.
        let mut made: Vec<LpState> = Vec::new();
        let mut positions = self.positions.clone();
        let mut hints = Vec::with_capacity(count - 1);
        let mut fits = true;
        for k in n..count {
            let source = &self.positions[k % n];
            let Some(at) = self.copy(source, (k / n) as f32, &period, &mut made, leaves) else {
                fits = false;
                break;
            };
            positions.push(at);
        }
        for k in 0..count - 1 {
            if !fits {
                break;
            }
            let i = k % n;
            let hint = if k < n - 1 && !use_midpoint(k) {
                Some(self.hints[k].clone())
            } else if i + 1 < n && !use_midpoint(k) {
                // As a stop's copy: its source's motion plus the period's.
                self.copy(&self.hints[i], (k / n) as f32, &period, &mut made, leaves)
            } else {
                // A newly authored hint or a boundary between two periods.
                let mid = crate::transform::Interpolate::interpolate(
                    &now(leaves, &positions[k]),
                    &now(leaves, &positions[k + 1]),
                    0.5,
                );
                mid.is_finite()
                    .then(|| {
                        let state = mid.rest(leaves);
                        made.push(state.clone());
                        positions[k]
                            .mean_motion(&positions[k + 1], &state, leaves)
                            .then_some(state)
                    })
                    .flatten()
            };
            match hint {
                Some(hint) => hints.push(hint),
                None => fits = false,
            }
        }
        if !fits {
            for state in made {
                state.release(leaves);
            }
            return false;
        }
        // Each copy's colour: its own leaves, moving as its source's.
        for k in n..count {
            let mut stop = self.stops[k % n].clone();
            stop.color = stop.color.map(|leaf| {
                let (value, velocity, target) = (
                    leaves.value(leaf),
                    leaves.velocity(leaf),
                    leaves.target(leaf),
                );
                let copy = leaves.rest(value);
                leaves.reseat(copy, value, velocity, target);
                copy
            });
            self.stops.push(stop);
        }
        for k in (0..n - 1).filter(|&k| use_midpoint(k)) {
            self.hints[k].clone().release(leaves);
        }
        self.positions = positions;
        self.hints = hints;
        true
    }

    /// `source` copied `turns` periods on, at its displayed position,
    /// moving as it does plus the period's own motion (R4.3); its state
    /// into `made`. `None` when the position or a velocity is past `f32`.
    fn copy(
        &self,
        source: &LpState,
        turns: f32,
        period: &LengthPercentage,
        made: &mut Vec<LpState>,
        leaves: &mut Leaves<'_>,
    ) -> Option<LpState> {
        let value = now(leaves, source).shifted(period, turns);
        if !value.is_finite() {
            return None;
        }
        let state = value.rest(leaves);
        made.push(state.clone());
        let n = self.stops.len();
        source
            .copy_motion(
                &state,
                leaves,
                turns,
                &self.positions[0],
                &self.positions[n - 1],
            )
            .then_some(state)
    }

    fn hint_items_for(
        &self,
        form: &Explicit,
        count: usize,
        leaves: &Leaves<'_>,
    ) -> Option<Vec<HintItem>> {
        // Keep midpoints as internal motion state. Only intervals with an
        // authored or still-moving outgoing hint consume a gradient item.
        // The interval joining two copies of a cycle has no authored hint.
        let mut hint_items = Vec::with_capacity(count.saturating_sub(1));
        let mut item_count = count;
        let mut interval_leaves = Vec::new();
        let mut moving_prefixes = None;
        for k in 0..count.saturating_sub(1) {
            let i = k % self.stops.len();
            let item = if form.authored_hints.get(k % form.colors.len()) == Some(&true) {
                HintItem::Authored
            } else {
                match self.hint_items.get(i) {
                    Some(HintItem::Authored) => HintItem::Departing,
                    Some(HintItem::Departing) => {
                        interval_leaves.clear();
                        self.positions[i].collect(&mut interval_leaves);
                        self.hints[i].collect(&mut interval_leaves);
                        self.positions[i + 1].collect(&mut interval_leaves);
                        let moving = moving_prefixes.get_or_insert_with(|| {
                            self.prefixes
                                .iter()
                                .filter_map(|p| {
                                    let mut raw = Vec::new();
                                    let first = p.operands.iter().position(|at| {
                                        raw.clear();
                                        at.collect(&mut raw);
                                        raw.iter().any(|&l| !leaves.rests_at_declaration(l))
                                    })?;
                                    Some((&p.form.values, first))
                                })
                                .collect::<Vec<_>>()
                        });
                        let prefix_moves = moving.iter().any(|(table, first)| {
                            [&self.positions[i], &self.hints[i], &self.positions[i + 1]]
                                .iter()
                                .any(|at| {
                                    at.last_prefix_operand(table)
                                        .is_some_and(|last| last >= *first)
                                })
                        });
                        if !prefix_moves
                            && interval_leaves
                                .iter()
                                .all(|&l| leaves.rests_at_declaration(l))
                        {
                            HintItem::Implicit
                        } else {
                            HintItem::Departing
                        }
                    }
                    _ => HintItem::Implicit,
                }
            };
            hint_items.push(item);
            item_count += usize::from(item != HintItem::Implicit);
        }
        (item_count <= MAX_ITEMS).then_some(hint_items)
    }

    fn retarget_prefix<'a>(
        &mut self,
        prefix: &PrefixForm,
        positions: impl Iterator<Item = &'a mut LengthPercentage>,
        leaves: &mut Leaves<'_>,
    ) {
        if let Some(active) = self
            .prefixes
            .iter_mut()
            .find(|p| p.form.layout == prefix.layout)
        {
            for (state, to) in active.operands.iter_mut().zip(&prefix.values.operands) {
                to.retarget(state, leaves);
            }
            // Reuse the active table's identity in every new prefix.
            for at in positions {
                *at = at.map_prefixes(|table| {
                    Arc::ptr_eq(table, &prefix.values).then(|| Arc::clone(&active.form.values))
                });
            }
        } else {
            self.prefixes.push(MovingPrefix::rest(prefix, leaves));
        }
    }

    /// Points the leaves at `form` (which corresponds). `false`, nothing
    /// changed, when a repeating pair's common cycle is not representable
    /// ([`cycle`], [`expand`](Self::expand)): the pair then cross-fades.
    #[must_use]
    fn retarget(&mut self, form: &Explicit, target: &Gradient, leaves: &mut Leaves<'_>) -> bool {
        // Stops, through the common cycle when repeating: first, as they
        // may not be representable, and nothing changes until all is.
        let repeating = self.family.repeating && !form.colors.is_empty() && !self.stops.is_empty();
        let n = self.stops.len();
        let count = if repeating {
            n / gcd(n, form.colors.len()) * form.colors.len()
        } else {
            n
        };
        let Some(hint_items) = self.hint_items_for(form, count, leaves) else {
            return false;
        };
        let (mut positions, mut hints) = if repeating {
            let Some(cycle) = cycle(form, count) else {
                return false;
            };
            cycle
        } else {
            (form.positions.clone(), form.hints.clone())
        };
        // Each colour's retarget, against the stop it will be: a copy is
        // its source's leaves, moving as they do.
        let mut plans = Vec::with_capacity(count);
        for (k, color) in form.colors.iter().cycle().take(count).enumerate() {
            let source = &self.stops[k % n];
            match plan_color(
                &source.color,
                source.space,
                color,
                self.options.stops,
                leaves,
            ) {
                Some(plan) => plans.push(plan),
                None => return false,
            }
        }
        if !self.expand(count, &hint_items, leaves) {
            return false;
        }
        if let Some(prefix) = &form.prefix {
            self.retarget_prefix(prefix, positions.iter_mut().chain(&mut hints), leaves);
        }
        // Geometry.
        match (&mut self.geometry, &form.geometry) {
            (
                GeometryState::Linear { angle, keyword },
                Geometry::Linear {
                    angle: to,
                    keyword: to_keyword,
                },
            ) => {
                let mut to = *to;
                if *keyword {
                    // A keyword's explicit form is an angle in [0°, 360°)
                    // (§7.4): turns the leaf made getting there go, its
                    // motion unchanged, so they never accumulate.
                    let from = leaves.target(*angle);
                    let turns = from - from.rem_euclid(360.0);
                    if turns != 0.0 {
                        leaves.shift(*angle, -turns);
                    }
                }
                if *keyword && *to_keyword {
                    // §7.4: keyword pairs more than 180° apart turn the
                    // short way: +360° on the smaller.
                    let from = leaves.target(*angle);
                    if (from - to).abs() > 180.0 {
                        if to < from {
                            to += 360.0;
                        } else {
                            leaves.shift(*angle, 360.0);
                        }
                    }
                }
                leaves.retarget(*angle, to);
                *keyword = *to_keyword;
            }
            (GeometryState::Radial { x, y, size }, Geometry::Radial { center, size: to }) => {
                center.x.retarget(x, leaves);
                center.y.retarget(y, leaves);
                if let (SizeState::Radii(a, b, circle), RadialSize::Radii(ta, tb, to_circle)) =
                    (size, to)
                {
                    leaves.retarget(*circle, f32::from(*to_circle));
                    ta.retarget(a, leaves);
                    tb.retarget(b, leaves);
                }
            }
            (GeometryState::Conic { from, x, y }, Geometry::Conic { from: to, center }) => {
                leaves.retarget(*from, *to);
                center.x.retarget(x, leaves);
                center.y.retarget(y, leaves);
            }
            _ => {}
        }
        for (at, to) in self.positions.iter_mut().zip(&positions) {
            to.retarget(at, leaves);
        }
        for (stop, plan) in self.stops.iter_mut().zip(plans) {
            apply_color(&stop.color, &mut stop.space, plan, leaves);
        }
        for (hint, to) in self.hints.iter_mut().zip(&hints) {
            to.retarget(hint, leaves);
        }
        self.hint_items = hint_items;
        self.target = target.clone();
        self.units = form.units;
        self.family = form.family.clone();
        true
    }

    /// The geometry's leaves.
    fn geometry_leaves(&self) -> Vec<Leaf> {
        let mut out = Vec::new();
        match &self.geometry {
            GeometryState::Linear { angle, .. } => out.push(*angle),
            GeometryState::Corner(_) => {}
            GeometryState::Radial { x, y, size } => {
                x.collect(&mut out);
                y.collect(&mut out);
                if let SizeState::Radii(a, b, circle) = size {
                    out.push(*circle);
                    a.collect(&mut out);
                    b.collect(&mut out);
                }
            }
            GeometryState::Conic { from, x, y } => {
                out.push(*from);
                x.collect(&mut out);
                y.collect(&mut out);
            }
        }
        out
    }

    /// Read each shared input once for the frame, then bind every position
    /// and hint to that immutable set of values.
    fn placement_reader<'a>(
        &'a self,
        reader: &'a dyn Reader,
    ) -> impl Fn(&LpState) -> LengthPercentage + 'a {
        let prefixes: Vec<_> = self
            .prefixes
            .iter()
            .map(|prefix| {
                let shown = PrefixValues::snapshot(
                    prefix
                        .operands
                        .iter()
                        .map(|at| LengthPercentage::read(at, reader))
                        .collect(),
                );
                (&prefix.form.values, shown)
            })
            .collect();
        move |state| {
            LengthPercentage::read(state, reader).map_prefixes(|table| {
                prefixes
                    .iter()
                    .find(|(key, _)| Arc::ptr_eq(key, table))
                    .map(|(_, shown)| Arc::clone(shown))
            })
        }
    }

    /// Number of items emitted when reading the animated placement.
    fn placed_item_count(&self) -> usize {
        self.stops.len()
            + self
                .hint_items
                .iter()
                .filter(|&&hint| hint != HintItem::Implicit)
                .count()
    }

    /// Each part that has reached its declaration keeps the authored geometry,
    /// placement or colour, including keywords and missing components.
    /// Other parts are read from their leaves, including parts an alternating
    /// cycle returns to its start.
    fn read(&self, reader: &dyn Reader) -> Gradient {
        let at_declaration =
            |leaves: &[Leaf]| leaves.iter().all(|leaf| reader.at_declaration(*leaf));
        if at_declaration(&self.leaves()) {
            return self.target.clone();
        }
        let lp = |state: &LpState| LengthPercentage::read(state, reader);
        let shape = if at_declaration(&self.geometry_leaves()) {
            self.target.shape.clone()
        } else {
            match &self.geometry {
                GeometryState::Linear { angle, .. } => {
                    Shape::Linear(Direction::Angle(Degrees(reader.at(*angle))))
                }
                GeometryState::Corner(corner) => Shape::Linear(Direction::ToCorner(*corner)),
                GeometryState::Radial { x, y, size } => {
                    let ending = match size {
                        // Used values: a radius below zero draws as zero.
                        SizeState::Radii(a, b, circle) => {
                            let radius =
                                |axis| LengthPercentage::max([lp(axis), LengthPercentage::ZERO]);
                            let (rx, ry) = (radius(a), radius(b));
                            if reader.at(*circle) == 1.0 && rx == ry && !rx.has_percentage() {
                                Ending::Circle(CircleSize::Radius(rx))
                            } else {
                                Ending::Ellipse(EllipseSize::Radii(rx, ry))
                            }
                        }
                        SizeState::Fixed(ending) => ending.clone(),
                    };
                    Shape::Radial(RadialShape {
                        ending,
                        center: Position { x: lp(x), y: lp(y) },
                    })
                }
                GeometryState::Conic { from, x, y } => Shape::Conic {
                    from: Degrees(reader.at(*from)),
                    center: Position { x: lp(x), y: lp(y) },
                },
            }
        };
        // The target's own stops, when the state's are them (not a
        // materialised common cycle).
        let authored: Vec<StopColor> = self
            .target
            .items()
            .iter()
            .filter_map(|item| match item {
                Item::Stop { color, .. } => Some(*color),
                Item::Hint(_) => None,
            })
            .collect();
        let aligned = authored.len() == self.stops.len();
        let color = |i: usize, stop: &StopColorState| {
            if aligned && at_declaration(&stop.color) {
                authored[i]
            } else {
                color_of(stop.space, stop.color.map(|leaf| reader.at(leaf)))
            }
        };
        let mut placement = Vec::new();
        for at in self.positions.iter().chain(&self.hints) {
            at.collect(&mut placement);
        }
        for prefix in &self.prefixes {
            prefix.collect(&mut placement);
        }
        // A snapshot keeps this buffer, including its capacity. Allow for its
        // emitted hints so one extra hint needn't double a long-lived list.
        let mut items = Vec::new();
        if aligned && at_declaration(&placement) {
            items.reserve_exact(self.target.items().len());
            let mut index = 0;
            for item in self.target.items() {
                items.push(match item {
                    Item::Stop { at, .. } => {
                        index += 1;
                        Item::Stop {
                            color: color(index - 1, &self.stops[index - 1]),
                            at: at.clone(),
                        }
                    }
                    hint @ Item::Hint(_) => hint.clone(),
                });
            }
        } else {
            items.reserve_exact(self.placed_item_count());
            let lp = self.placement_reader(reader);
            for (i, stop) in self.stops.iter().enumerate() {
                if i > 0 && self.hint_items[i - 1] != HintItem::Implicit {
                    items.push(Item::Hint(LineOffset(lp(&self.hints[i - 1]))));
                }
                items.push(Item::Stop {
                    color: color(i, stop),
                    at: Some(LineOffset(lp(&self.positions[i]))),
                });
            }
        }
        // The line's own method, kept whatever the stop colours read as.
        let (space, hue) = self.family.method;
        Gradient {
            shape,
            items: items.into(),
            interpolation: interpolation_of(space, hue),
            repeating: self.family.repeating,
        }
    }
}

/// The interpolation method that uses `space` and `hue`.
fn interpolation_of(space: ColorSpace, hue: HueMethod) -> Interpolation {
    use super::color::{PolarSpace, RectangularSpace};
    match space {
        ColorSpace::Lch => Interpolation::Polar(PolarSpace::Lch, hue),
        ColorSpace::Oklch => Interpolation::Polar(PolarSpace::Oklch, hue),
        ColorSpace::Hsl => Interpolation::Polar(PolarSpace::Hsl, hue),
        ColorSpace::Hwb => Interpolation::Polar(PolarSpace::Hwb, hue),
        ColorSpace::Srgb => Interpolation::Rectangular(RectangularSpace::Srgb),
        ColorSpace::SrgbLinear => Interpolation::Rectangular(RectangularSpace::SrgbLinear),
        ColorSpace::DisplayP3 => Interpolation::Rectangular(RectangularSpace::DisplayP3),
        ColorSpace::DisplayP3Linear => {
            Interpolation::Rectangular(RectangularSpace::DisplayP3Linear)
        }
        ColorSpace::A98Rgb => Interpolation::Rectangular(RectangularSpace::A98Rgb),
        ColorSpace::ProphotoRgb => Interpolation::Rectangular(RectangularSpace::ProphotoRgb),
        ColorSpace::Rec2020 => Interpolation::Rectangular(RectangularSpace::Rec2020),
        ColorSpace::Lab => Interpolation::Rectangular(RectangularSpace::Lab),
        ColorSpace::Oklab => Interpolation::Rectangular(RectangularSpace::Oklab),
        ColorSpace::XyzD50 => Interpolation::Rectangular(RectangularSpace::XyzD50),
        ColorSpace::XyzD65 => Interpolation::Rectangular(RectangularSpace::XyzD65),
    }
}

/// A reader of where the leaves would be `dt` seconds on at their current
/// velocities: differentiates what depends on them.
struct Ahead<'a, 'b>(&'a Leaves<'b>, f32);

impl Reader for Ahead<'_, '_> {
    fn at(&self, leaf: Leaf) -> f32 {
        self.0.value(leaf) + self.1 * self.0.velocity(leaf)
    }

    fn at_declaration(&self, leaf: Leaf) -> bool {
        self.0.rests_at_declaration(leaf)
    }

    fn clock(&self) -> u64 {
        self.0.clock
    }
}

/// A reader of the leaves' current values, for use while retargeting.
#[allow(non_camel_case_types)]
struct Live_Now<'a, 'b>(&'a Leaves<'b>);

impl Reader for Live_Now<'_, '_> {
    fn at(&self, leaf: Leaf) -> f32 {
        self.0.value(leaf)
    }

    fn at_declaration(&self, leaf: Leaf) -> bool {
        self.0.rests_at_declaration(leaf)
    }

    fn clock(&self) -> u64 {
        self.0.clock
    }
}

/// A stop colour's retarget (R4.7), formed before any leaf changes.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ColorPlan {
    space: LeafSpace,
    /// The leaves converted into the new space: (position, velocity).
    converted: Option<[(f32, f32); 4]>,
    /// A powerless hue's jump: the hue leaf and where it rests.
    jump: Option<(usize, f32)>,
    /// Turns taken off the hue leaf (renormalised), and which leaf.
    shift: Option<(usize, f32)>,
    goal: [f32; 4],
}

/// Points a stop's colour leaves at `color` (R4.7): in the pair's space,
/// converting the state's leaves — position and velocity — when the space
/// changes; a missing target component keeps the leaf's position; polar
/// hues unwrap against the current position.
///
/// `None` when a converted position or velocity, or the goal, is past
/// `f32`: the pair is then not representable leaf by leaf.
pub(crate) fn plan_color(
    stop_color: &[Leaf; 4],
    stop_space: LeafSpace,
    color: &StopColor,
    stops: StopAnimation,
    leaves: &Leaves<'_>,
) -> Option<ColorPlan> {
    let space = leaf_space(stops, stop_space.legacy, color.is_legacy());
    let mut now = stop_color.map(|leaf| leaves.value(leaf));
    let mut converted = None;
    if space.space != stop_space.space {
        let velocity = stop_color.map(|leaf| leaves.velocity(leaf));
        let to = convert_leaves(stop_space.space, space.space, now);
        let h = 1e-3_f32;
        let ahead: [f32; 4] = std::array::from_fn(|i| now[i] + velocity[i] * h);
        let ahead = convert_leaves(stop_space.space, space.space, ahead);
        let pairs: [(f32, f32); 4] = std::array::from_fn(|i| (to[i], (ahead[i] - to[i]) / h));
        if !pairs.iter().all(|(p, v)| p.is_finite() && v.is_finite()) {
            return None;
        }
        now = to;
        converted = Some(pairs);
    }
    let (current, current_alpha) = unpremultiply(space.space, now);
    let (target, alpha) = components(color, space.space);
    let alpha = alpha.unwrap_or(current_alpha);
    let mut plain: [f64; 3] = std::array::from_fn(|i| target[i].unwrap_or(current[i]));
    let (mut jump, mut shift) = (None, None);
    if let (Some(method), Some(h)) = (space.hue, color::hue_index(space.space)) {
        let target_powerless = target[h].is_none() || powerless(space.space, plain);
        let current_powerless = powerless(space.space, current);
        if target_powerless {
            // The missing hue takes the current one's: carried forward.
            plain[h] = current[h];
        } else if current_powerless {
            // A powerless hue jumps, invisibly: its chroma is within ε.
            let to = target[h].unwrap_or(0.0).rem_euclid(360.0) as f32;
            jump = Some((h, to));
            now[h] = to;
            plain[h] = f64::from(to);
        } else {
            let at = f64::from(now[h]);
            let base = at.rem_euclid(360.0);
            let (a, b) = color::fix_hues(base, target[h].unwrap_or(0.0).rem_euclid(360.0), method);
            plain[h] = at + (b - a);
        }
        // Renormalised far from zero, the motion unchanged.
        let position = f64::from(now[h]);
        if position.abs() > 720.0 || plain[h].abs() > 720.0 {
            let turns = (position / 360.0).trunc() * 360.0;
            shift = Some((h, -(turns as f32)));
            plain[h] -= turns;
        }
    }
    let goal = premultiply(space.space, plain, alpha);
    goal.iter().all(|v| v.is_finite()).then_some(ColorPlan {
        space,
        converted,
        jump,
        shift,
        goal,
    })
}

/// Carries out [`plan_color`]'s plan.
pub(crate) fn apply_color(
    stop_color: &[Leaf; 4],
    stop_space: &mut LeafSpace,
    plan: ColorPlan,
    leaves: &mut Leaves<'_>,
) {
    if let Some(pairs) = plan.converted {
        for (leaf, (position, velocity)) in stop_color.iter().zip(pairs) {
            leaves.reseat(*leaf, position, velocity, position);
        }
    }
    *stop_space = plan.space;
    if let Some((h, to)) = plan.jump {
        leaves.reseat(stop_color[h], to, 0.0, to);
    }
    if let Some((h, delta)) = plan.shift
        && delta != 0.0
    {
        leaves.shift(stop_color[h], delta);
    }
    for (leaf, value) in stop_color.iter().zip(plan.goal) {
        leaves.retarget(*leaf, value);
    }
}

impl Structure for Animated {
    type State = MixState;
    type Output = GradientMix;

    fn rest(&self, leaves: &mut Leaves<'_>) -> MixState {
        let form = explicit(&self.gradient, self.options.reference);
        MixState {
            sampling_state: 1,
            terms: vec![Term {
                weight: leaves.rest(1.0),
                body: body_of(&form, &self.gradient, self.options, leaves),
            }],
        }
    }

    fn retarget(&self, state: &mut MixState, leaves: &mut Leaves<'_>) {
        let form = explicit(&self.gradient, self.options.reference);
        rebase_if_clipped(state, leaves);
        let mut found = None;
        for (index, term) in state.terms.iter_mut().enumerate() {
            if found.is_some() {
                break;
            }
            let body = std::mem::replace(&mut term.body, Body::Snapshot(Snapshot::placeholder()));
            let (body, matched) = retarget_body(body, &form, self, leaves);
            term.body = body;
            if matched {
                found = Some(index);
            }
        }
        if let Some(index) = found {
            for (i, term) in state.terms.iter().enumerate() {
                leaves.retarget(term.weight, if i == index { 1.0 } else { 0.0 });
            }
        } else {
            for term in &state.terms {
                leaves.retarget(term.weight, 0.0);
            }
            let body = body_of(&form, &self.gradient, self.options, leaves);
            state.terms.push(Term {
                weight: leaves.enter(0.0, 1.0),
                body,
            });
        }
        bound(state, leaves);
    }

    fn timelines(state: &MixState) -> Vec<Leaf> {
        state
            .terms
            .iter()
            .filter_map(|term| match &term.body {
                Body::Switch(switch) => Some(switch.timeline),
                _ => None,
            })
            .collect()
    }

    /// A pending switch's timeline comes from the curve: a new curve starts
    /// a new one, from what is shown (R4.8's retarget mid-timeline).
    fn restart_timelines(state: &mut MixState, leaves: &mut Leaves<'_>) {
        for term in &mut state.terms {
            // One that has switched already shows its next state for good.
            if let Body::Switch(switch) = &term.body
                && switch.switched(leaves.value(switch.timeline), leaves.clock)
            {
                let Body::Switch(switch) =
                    std::mem::replace(&mut term.body, Body::Snapshot(Snapshot::placeholder()))
                else {
                    unreachable!()
                };
                leaves.release(switch.timeline);
                term.body = Body::Live(switch.next);
                continue;
            }
            if let Body::Switch(switch) = &mut term.body {
                let (curve, threshold, after) =
                    timeline(leaves.curve(), switch.next.options.discrete);
                leaves.release(switch.timeline);
                switch.timeline = leaves.enter_with(curve, 0.0, 1.0);
                switch.threshold = threshold;
                switch.at = instant(leaves.clock, after);
            }
        }
    }

    fn prune(state: &mut MixState, leaves: &mut Leaves<'_>) {
        // A switch that has happened, and rests, is its next state.
        for term in &mut state.terms {
            if let Body::Switch(switch) = &term.body
                && leaves.rests_at(switch.timeline, 1.0)
            {
                let Body::Switch(switch) =
                    std::mem::replace(&mut term.body, Body::Snapshot(Snapshot::placeholder()))
                else {
                    unreachable!()
                };
                leaves.release(switch.timeline);
                term.body = Body::Live(switch.next);
            }
            // Collapse a materialised common cycle once it reaches the declaration.
            if let Body::Live(live) = &term.body
                && live.family.repeating
                && live
                    .leaves()
                    .iter()
                    .all(|leaf| leaves.rests_at_declaration(*leaf))
            {
                let form = explicit(&live.target, live.options.reference);
                if form.colors.len() != live.stops.len() {
                    let Body::Live(live) =
                        std::mem::replace(&mut term.body, Body::Snapshot(Snapshot::placeholder()))
                    else {
                        unreachable!()
                    };
                    let rested = body_of(&form, &live.target, live.options, leaves);
                    live.release(leaves);
                    term.body = rested;
                }
            }
        }
        // Retired expression nodes inside every live state go, as they
        // would from a length animated alone.
        for term in &mut state.terms {
            match &mut term.body {
                Body::Live(live) => live.prune_expressions(leaves),
                Body::Switch(switch) => switch.next.prune_expressions(leaves),
                Body::Snapshot(_) | Body::Whole(_) => {}
            }
        }
        // A term at rest at weight 0 contributes exactly nothing; one
        // leaving below a quarter step of influence, next to nothing.
        let total: f32 = state
            .terms
            .iter()
            .map(|term| leaves.value(term.weight).clamp(0.0, 1.0))
            .sum();
        let mut kept = Vec::with_capacity(state.terms.len());
        for term in std::mem::take(&mut state.terms) {
            let shown = leaves.value(term.weight).clamp(0.0, 1.0);
            let leaving = leaves.target(term.weight) == 0.0;
            let negligible = total > 0.0 && shown / total <= PRUNE_WEIGHT;
            if leaves.rests_at(term.weight, 0.0)
                || (leaving && negligible && leaves.rests_at_declaration(term.weight))
            {
                release_term(term, leaves);
            } else {
                kept.push(term);
            }
        }
        if kept.is_empty() {
            return;
        }
        state.terms = kept;
    }

    fn read(state: &MixState, reader: &dyn Reader) -> GradientMix {
        let mut terms: Vec<(f32, MixTerm)> = Vec::with_capacity(state.terms.len());
        for term in &state.terms {
            let weight = reader.at(term.weight).clamp(0.0, 1.0);
            if weight > 0.0 {
                terms.push((weight, read_body(&term.body, reader)));
            }
        }
        if terms.is_empty() {
            // Every weight pinned at 0 at once: the heaviest spring shows.
            let heaviest = state
                .terms
                .iter()
                .max_by(|a, b| reader.at(a.weight).total_cmp(&reader.at(b.weight)));
            if let Some(term) = heaviest {
                terms.push((1.0, read_body(&term.body, reader)));
            }
        }
        normalise(&mut terms);
        GradientMix {
            terms: terms.into(),
        }
    }
}

fn read_body(body: &Body, reader: &dyn Reader) -> MixTerm {
    match body {
        Body::Live(live) => MixTerm::Gradient(live.read(reader)),
        Body::Switch(switch) => {
            if switch.switched(reader.at(switch.timeline), reader.clock()) {
                MixTerm::Gradient(switch.next.read(reader))
            } else {
                MixTerm::Gradient(switch.shown.clone())
            }
        }
        Body::Snapshot(snapshot) => MixTerm::Snapshot(snapshot.clone()),
        Body::Whole(gradient) => MixTerm::Gradient(gradient.clone()),
    }
}

fn release_term(term: Term, leaves: &mut Leaves<'_>) {
    leaves.release(term.weight);
    match term.body {
        Body::Live(live) => live.release(leaves),
        Body::Switch(switch) => {
            leaves.release(switch.timeline);
            switch.next.release(leaves);
        }
        Body::Snapshot(_) | Body::Whole(_) => {}
    }
}

/// Retargets one term's body if it corresponds to `form`; returns the
/// body (perhaps replaced) and whether it did.
fn retarget_body(
    body: Body,
    form: &Explicit,
    target: &Animated,
    leaves: &mut Leaves<'_>,
) -> (Body, bool) {
    let reference = target.options.reference;
    match body {
        Body::Live(mut live) => {
            live.options = target.options;
            live.convert_fixed(reference, leaves);
            if !live.corresponds(form) {
                return (Body::Live(live), false);
            }
            if mixes_units(live.units, form.units) && live.target != target.gradient {
                // §7.4: abrupt, once, on the timeline (R4.8).
                let shown = live.read(&Live_Now(leaves));
                let Some(next) = Live::rest(form, &target.gradient, target.options, leaves) else {
                    // Not representable leaf by leaf: a cross-fade.
                    return (Body::Live(live), false);
                };
                let (curve, threshold, after) = timeline(leaves.curve(), target.options.discrete);
                let at = instant(leaves.clock, after);
                let timeline = leaves.enter_with(curve, 0.0, 1.0);
                live.release(leaves);
                return (
                    Body::Switch(Box::new(Switch {
                        shown,
                        timeline,
                        threshold,
                        at,
                        next,
                    })),
                    true,
                );
            }
            // Not representable leaf by leaf (a common cycle or a colour
            // past `f32`): no correspondence, a cross-fade.
            let matched = live.retarget(form, &target.gradient, leaves);
            (Body::Live(live), matched)
        }
        Body::Switch(switch) => {
            let switched = switch.switched(leaves.value(switch.timeline), leaves.clock);
            if switched {
                // The switch has happened: what shows is `next`, a live
                // state like any other.
                leaves.release(switch.timeline);
                return retarget_body(Body::Live(switch.next), form, target, leaves);
            }
            // Still showing `shown`. Back to it: no switch at all.
            if switch.shown == target.gradient {
                leaves.release(switch.timeline);
                switch.next.release(leaves);
                return (
                    body_of(form, &target.gradient, target.options, leaves),
                    true,
                );
            }
            let shown_form = explicit(&switch.shown, reference);
            // The displayed side was held still. Retire the pending side even
            // when this term must fade out, so its obsolete switch cannot fire.
            leaves.release(switch.timeline);
            switch.next.release(leaves);
            let shown = body_of(&shown_form, &switch.shown, target.options, leaves);
            retarget_body(shown, form, target, leaves)
        }
        Body::Snapshot(snapshot) => (Body::Snapshot(snapshot), false),
        // Held whole: it stays only as the same gradient.
        Body::Whole(gradient) => {
            let same = gradient == target.gradient;
            (Body::Whole(gradient), same)
        }
    }
}

impl Live {
    /// With a box now known, keywords held as keywords become lengths,
    /// at their displayed (resting) values.
    fn convert_fixed(&mut self, reference: Option<Size>, leaves: &mut Leaves<'_>) {
        let Some(size) = reference else {
            return;
        };
        match &mut self.geometry {
            GeometryState::Corner(corner) => {
                let angle = super::resolve::linear_angle(Direction::ToCorner(*corner), size) as f32;
                self.geometry = GeometryState::Linear {
                    angle: leaves.rest(angle),
                    keyword: true,
                };
            }
            GeometryState::Radial { x, y, size: state } => {
                if let SizeState::Fixed(ending) = state {
                    // The keyword's radii follow a moving centre: the
                    // lengths keep that motion (R4.3), by a central
                    // difference over a millisecond.
                    const DT: f32 = 1e-3;
                    let centre = |reader: &dyn Reader| {
                        [
                            f64::from(LengthPercentage::read(x, reader).resolve(size.width)),
                            f64::from(LengthPercentage::read(y, reader).resolve(size.height)),
                        ]
                    };
                    let radii = |reader: &dyn Reader| {
                        super::resolve::radii(ending, centre(reader), size)
                            .ok()
                            .map(|(rx, ry, _)| [rx, ry])
                    };
                    let converted = radii(&Live_Now(leaves)).map(|[rx, ry]| {
                        let velocity = match (radii(&Ahead(leaves, DT)), radii(&Ahead(leaves, -DT)))
                        {
                            (Some(ahead), Some(behind)) => [0, 1]
                                .map(|i| ((ahead[i] - behind[i]) / (2.0 * f64::from(DT))) as f32),
                            _ => [0.0; 2],
                        };
                        ([rx as f32, ry as f32], velocity)
                    });
                    // Radii or their motion past `f32` stay a keyword, as
                    // with no box: not representable as lengths.
                    let converted = converted.filter(|(radii, velocity)| {
                        radii.iter().chain(velocity).all(|v| v.is_finite())
                    });
                    if let Some(([rx, ry], velocity)) = converted {
                        let (a, b) = (
                            LengthPercentage::px(rx).rest(leaves),
                            LengthPercentage::px(ry).rest(leaves),
                        );
                        a.move_px(velocity[0], leaves);
                        b.move_px(velocity[1], leaves);
                        *state = SizeState::Radii(
                            a,
                            b,
                            leaves.rest(f32::from(matches!(ending, Ending::Circle(_)))),
                        );
                    }
                }
            }
            _ => return,
        }
        let geometry = match &self.geometry {
            GeometryState::Linear { angle, keyword } => Geometry::Linear {
                angle: leaves.value(*angle),
                keyword: *keyword,
            },
            GeometryState::Radial {
                size: SizeState::Radii(..),
                ..
            } => Geometry::Radial {
                center: Position::center(),
                size: RadialSize::Radii(LengthPercentage::ZERO, LengthPercentage::ZERO, false),
            },
            _ => return,
        };
        self.family = family_of(&self.target, &geometry, self.stops.len());
        self.family.count = (!self.family.repeating).then_some(self.stops.len());
    }
}

/// R4.10: when a weight is outside [0, 1], what is displayed becomes the
/// state: each weight at its displayed (normalised) value, moving at its
/// displayed velocity (0 where it was pinned).
fn rebase_if_clipped(state: &mut MixState, leaves: &mut Leaves<'_>) {
    let values: Vec<f32> = state.terms.iter().map(|t| leaves.value(t.weight)).collect();
    if values.iter().all(|w| (0.0..=1.0).contains(w)) {
        return;
    }
    let shown: Vec<f32> = values.iter().map(|w| w.clamp(0.0, 1.0)).collect();
    let total: f32 = shown.iter().sum();
    if total <= 0.0 {
        return;
    }
    let rates: Vec<f32> = state
        .terms
        .iter()
        .zip(&values)
        .map(|(t, w)| {
            if (0.0..=1.0).contains(w) {
                leaves.velocity(t.weight)
            } else {
                0.0
            }
        })
        .collect();
    // In `f64`: `total²` underflows `f32` for a tiny total. A velocity
    // still past `f32` (a total near zero, shares changing faster than
    // `f32` holds) is not representable: that weight is left still.
    let total64 = f64::from(total);
    let total_rate: f64 = rates.iter().copied().map(f64::from).sum();
    for (i, term) in state.terms.iter().enumerate() {
        let position = shown[i] / total;
        let (rate, share) = (f64::from(rates[i]), f64::from(shown[i]));
        let velocity = ((rate * total64 - share * total_rate) / (total64 * total64)) as f32;
        let velocity = if velocity.is_finite() { velocity } else { 0.0 };
        let target = leaves.target(term.weight);
        leaves.reseat(term.weight, position, velocity, target);
    }
    // Pinned at zero, a term is gone from the display: exactly nothing.
    let mut kept = Vec::with_capacity(state.terms.len());
    for (term, shown) in std::mem::take(&mut state.terms).into_iter().zip(shown) {
        if shown == 0.0 {
            release_term(term, leaves);
        } else {
            kept.push(term);
        }
    }
    state.terms = kept;
}

/// N3: at most [`MAX_TERMS`]; the oldest beyond freeze into one snapshot,
/// its weight their weights' sum, moving at their summed velocity.
fn bound(state: &mut MixState, leaves: &mut Leaves<'_>) {
    if state.terms.len() <= MAX_TERMS {
        return;
    }
    let frozen = state.terms.len() - MAX_TERMS + 1;
    let group: Vec<Term> = state.terms.drain(..frozen).collect();
    let weights: Vec<f32> = group
        .iter()
        .map(|t| leaves.value(t.weight).clamp(0.0, 1.0))
        .collect();
    let total: f32 = weights.iter().sum();
    let mut terms = Vec::new();
    let mut error = None;
    for (term, w) in group.iter().zip(&weights) {
        let share = if total > 0.0 {
            w / total
        } else {
            1.0 / group.len() as f32
        };
        if share == 0.0 {
            continue;
        }
        match read_body(&term.body, &Live_Now(leaves)) {
            MixTerm::Gradient(gradient) => {
                if let Some((weight, _)) = terms.iter_mut().find(|(_, g)| *g == gradient) {
                    *weight += share;
                } else {
                    terms.push((share, gradient));
                }
            }
            MixTerm::Snapshot(snapshot) => {
                // The previous snapshot is always the oldest term. Its
                // retained gradients are already distinct.
                error.clone_from(&snapshot.0.error);
                if let Some(error) = error.as_mut() {
                    for value in error.iter_mut().flatten() {
                        *value *= share;
                    }
                }
                for (inner, gradient) in snapshot.terms() {
                    let weight = share * inner;
                    if weight > 0.0 {
                        terms.push((weight, gradient.clone()));
                    }
                }
            }
        }
    }
    compact_snapshot(&mut terms, &mut error, &mut state.sampling_state);
    normalise(&mut terms);
    // Summed in `f64`: finite weights, however many, sum representably.
    let (mut position, mut velocity, mut target) = (0.0_f64, 0.0_f64, 0.0_f64);
    for term in &group {
        position += f64::from(leaves.value(term.weight));
        velocity += f64::from(leaves.velocity(term.weight));
        target += f64::from(leaves.target(term.weight));
    }
    // Saturated: overshooting eases' weights or springs' velocities can
    // sum past `f32`.
    let (position, velocity, target) = (
        crate::spring::saturate(position),
        crate::spring::saturate(velocity),
        crate::spring::saturate(target),
    );
    for term in group {
        release_term(term, leaves);
    }
    let weight = leaves.rest(position);
    leaves.reseat(weight, position, velocity, target);
    state.terms.insert(
        0,
        Term {
            weight,
            body: Body::Snapshot(Snapshot::new(terms, error)),
        },
    );
}

/// Sample points used to balance errors from successive compactions.
/// Several extents distinguish relative from fixed lengths.
/// These samples guide the choice only, never supply a rendered pixel.
type ColorSamples = [[f32; 4]; 48];

fn color_samples(g: &Gradient) -> ColorSamples {
    let mut samples = [[0.0; 4]; 48];
    for (grid, size) in samples.as_chunks_mut::<16>().0.iter_mut().zip([
        Size::new(64.0, 128.0),
        Size::new(256.0, 256.0),
        Size::new(1024.0, 512.0),
    ]) {
        if let Ok(resolved) = g.resolve(size) {
            for (i, pixel) in grid.iter_mut().enumerate() {
                // A rank-1 lattice covers 16 distinct rows and columns.
                let p = [
                    (i as f32 + 0.5) * size.width / 16.0,
                    (((i * 7) % 16) as f32 + 0.5) * size.height / 16.0,
                ];
                let field = resolved.field();
                *pixel = resolved.sample(field.t_at(field.relative(p)));
            }
        }
    }
    samples
}

/// Replace the two lightest contributions by one of their gradients,
/// with their combined weight. Choose the smaller accumulated squared
/// colour error. Where the sampled colours tie, choose by weight.
/// Keep original gradient definitions so each resolves at the actual
/// draw size, including hard stops and absolute lengths.
fn compact_snapshot(
    terms: &mut Vec<(f32, Gradient)>,
    error: &mut Option<Box<ColorSamples>>,
    sampling_state: &mut u64,
) {
    if terms.len() <= MAX_SNAPSHOT_GRADIENTS {
        return;
    }
    // A retarget adds at most one new gradient to an existing snapshot.
    debug_assert_eq!(terms.len(), MAX_SNAPSHOT_GRADIENTS + 1);
    terms.select_nth_unstable_by(1, |a, b| a.0.total_cmp(&b.0));
    // xorshift64*: deterministic per animation, independent of other
    // keys, draws and reads. Only a new compaction advances it.
    *sampling_state ^= *sampling_state >> 12;
    *sampling_state ^= *sampling_state << 25;
    *sampling_state ^= *sampling_state >> 27;
    let bits = sampling_state.wrapping_mul(0x2545_f491_4f6c_dd1d);
    let sample = (bits >> 11) as f64 / (1_u64 << 53) as f64;
    let sum = terms[0].0 + terms[1].0;
    let mut delta = color_samples(&terms[0].1);
    for (d, b) in delta
        .as_flattened_mut()
        .iter_mut()
        .zip(color_samples(&terms[1].1).as_flattened())
    {
        *d -= b;
    }
    let error = error.get_or_insert_with(|| Box::new([[0.0; 4]; 48]));
    // Keeping a shifts the displayed colour by weight_b * (a - b);
    // keeping b shifts it by -weight_a * (a - b).
    let coefficients = [terms[1].0, -terms[0].0];
    let costs = coefficients.map(|coefficient| {
        error
            .as_flattened()
            .iter()
            .zip(delta.as_flattened())
            .map(|(e, d)| f64::from(e + coefficient * d).powi(2))
            .sum::<f64>()
    });
    let keep = usize::from(
        costs[1] < costs[0]
            || (costs[0] == costs[1] && sample * f64::from(sum) >= f64::from(terms[0].0)),
    );
    for (e, d) in error
        .as_flattened_mut()
        .iter_mut()
        .zip(delta.as_flattened())
    {
        *e += coefficients[keep] * d;
    }
    terms[keep].0 = sum;
    terms.swap_remove(1 - keep);
}

#[cfg(test)]
impl MixState {
    fn first_live(&self) -> &Live {
        self.terms
            .iter()
            .find_map(|term| match &term.body {
                Body::Live(live) => Some(live),
                _ => None,
            })
            .expect("a live term")
    }

    /// The first live term's first hint's pixel leaf, and its first and
    /// last stops' pixel leaves.
    pub(crate) fn motion_probe(&self) -> (Leaf, Leaf, Leaf) {
        let live = self.first_live();
        let px = |state: &LpState| {
            let mut out = Vec::new();
            state.collect(&mut out);
            out[0]
        };
        (
            px(&live.hints[0]),
            px(&live.positions[0]),
            px(&live.positions[live.positions.len() - 1]),
        )
    }

    /// The radial centre's x pixel leaf and, once lengths, the radii's.
    pub(crate) fn radial_probe(&self) -> (Leaf, Option<(Leaf, Leaf)>) {
        let px = |state: &LpState| {
            let mut out = Vec::new();
            state.collect(&mut out);
            out[0]
        };
        match &self.first_live().geometry {
            GeometryState::Radial { x, size, .. } => (
                px(x),
                match size {
                    SizeState::Radii(a, b, _) => Some((px(a), px(b))),
                    SizeState::Fixed(_) => None,
                },
            ),
            _ => panic!("not radial"),
        }
    }

    /// Every stop position's and every hint's state, in order.
    pub(crate) fn position_states(&self) -> (Vec<LpState>, Vec<LpState>) {
        let Some(live) = self.terms.iter().find_map(|term| match &term.body {
            Body::Live(live) => Some(live),
            _ => None,
        }) else {
            return (Vec::new(), Vec::new());
        };
        (live.positions.clone(), live.hints.clone())
    }

    /// Every hint's pixel leaf, in order.
    pub(crate) fn hint_probe(&self) -> Vec<Leaf> {
        self.first_live()
            .hints
            .iter()
            .map(|hint| {
                let mut out = Vec::new();
                hint.collect(&mut out);
                out[0]
            })
            .collect()
    }

    /// Every stop's pixel leaf, in order.
    pub(crate) fn stop_probe(&self) -> Vec<Leaf> {
        self.first_live()
            .positions
            .iter()
            .map(|at| {
                let mut out = Vec::new();
                at.collect(&mut out);
                out[0]
            })
            .collect()
    }

    /// The first term's gradient, read through `reader`.
    pub(crate) fn read_term(&self, reader: &dyn Reader) -> Gradient {
        match read_body(&self.terms[0].body, reader) {
            MixTerm::Gradient(gradient) => gradient,
            MixTerm::Snapshot(_) => panic!("a live term"),
        }
    }

    /// How many cross-fade terms it holds.
    pub(crate) fn term_count(&self) -> usize {
        self.terms.len()
    }

    /// Each term's weight leaf.
    pub(crate) fn weight_leaves(&self) -> Vec<Leaf> {
        self.terms.iter().map(|term| term.weight).collect()
    }

    /// The hue leaf of stop `stop` of the first live term, if polar.
    pub(crate) fn hue_leaf(&self, stop: usize) -> Option<Leaf> {
        self.terms.iter().find_map(|term| match &term.body {
            Body::Live(live) => {
                let stop = live.stops.get(stop)?;
                color::hue_index(stop.space.space).map(|h| stop.color[h])
            }
            _ => None,
        })
    }

    /// How many stops its first live term holds.
    pub(crate) fn stop_count(&self) -> usize {
        self.terms
            .iter()
            .find_map(|term| match &term.body {
                Body::Live(live) => Some(live.stops.len()),
                _ => None,
            })
            .unwrap_or(0)
    }
}

#[cfg(test)]
#[path = "motion_tests.rs"]
mod tests;
