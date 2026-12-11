//! Gradients animated leaf by leaf: CSS Images 4 §7.4 under any curve.
//!
//! [`Motion::to`](crate::Motion::to) and
//! [`Motion::to_with`](crate::Motion::to_with) animate a [`Gradient`] the way
//! the engine animates any structured value: every number of its explicit
//! form (§7.4) is a leaf with its own spring or ease. Two gradients that §7.4
//! interpolates — the same function, the same number of stops unless both
//! repeat, the same interpolation method — *correspond*, and the leaves
//! of one retarget to the other's, keeping their velocity. Repeating
//! gradients correspond whatever their stop counts: both lists are indexed
//! through their common cycle (the lcm of the counts), materialised as
//! leaves. Gradients that do not correspond cross-fade (§7.1): each is a
//! *term* of the value, weighted by a spring leaf of its own, the old terms'
//! weights going to 0 and the new one's rising from 0. A pair that fails
//! only §7.4's third constraint (a mix of lengths and percentages)
//! switches abruptly, once, on a monotonic timeline.
//!
//! What a handle reads is a [`GradientMix`]: the terms and their weights.
//! Each weight is its spring's value clamped to [0, 1] (cross-fade
//! percentages cannot leave 0–100%), the weights normalised over the terms.
//! Under a bouncy spring a weight can overshoot: the blend then holds still
//! (pinned at 0 or 1) while the spring is beyond the range, and moves back
//! into range as it returns. The spring itself is never clamped, and the
//! value is settled only when every spring is.

use std::cmp::Ordering as CmpOrdering;
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use iced_core::{Degrees, Size};

use super::prefix::{copy_motion, move_px, ordering_offset};
use super::{
    CircleSize, Corner, Direction, EllipseSize, Ending, Gradient, Item, LineOffset, MAX_ITEMS,
    Position, RadialShape, Shape,
};
use crate::color::{ColorSpace, HueMethod, Interpolation, PolarSpace, RectangularSpace, StopColor};
use crate::structured::{
    ColorAnimation, ColorPlan, Leaf, LeafSpace, Leaves, Reader, Structure, apply_color, color_of,
    instant, leaf_space, plan_color, plan_settled_color, rest_leaves, timeline,
};
use crate::timing::TimingFunction;
use crate::values::length_percentage::Moving;
use crate::values::{LengthPercentage, Offset};
use crate::{Anim, Curve, Motion, MotionKey, Target};

type LpState = <LengthPercentage as Structure>::State;

/// The most cross-fade terms a gradient value evaluates per pixel; past
/// it the oldest are frozen into one [`Snapshot`].
pub const MAX_TERMS: usize = 8;

/// Maximum distinct gradients an interrupted animation freezes for the
/// renderer. With 257 candidates, even the second lightest has at most
/// 1/256 of the weight (one 8-bit step of a unit-range channel).
const MAX_SNAPSHOT_GRADIENTS: usize = 256;

/// A leaving term whose displayed weight is below this — a quarter of an
/// 8-bit step of influence on any channel — is dropped.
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

/// Gradients frozen into one cross-fade term: a renderer rasterises
/// it once, at the size it is first drawn, and rescales that raster
/// afterwards, so its cost per pixel no longer grows with its terms.
#[derive(Debug, Clone)]
pub struct Snapshot(Arc<SnapshotInner>);

#[derive(Debug)]
struct SnapshotParent {
    id: u64,
    weight: f32,
    added: Box<[(f32, Gradient)]>,
}

#[derive(Debug)]
struct SnapshotInner {
    id: u64,
    terms: Vec<(f32, Gradient)>,
    /// Sampled difference between this snapshot and its uncompacted mix.
    error: Option<Box<ColorSamples>>,
    /// Immediate predecessor snapshot and the newly frozen gradients folded
    /// onto it, when formed incrementally from a prior snapshot.
    parent: Option<SnapshotParent>,
}

/// Snapshots taken since the process started: diagnostics.
static SNAPSHOTS: AtomicU64 = AtomicU64::new(0);

/// Number of [`Snapshot`] values created since the process started.
#[must_use]
pub fn snapshot_count() -> u64 {
    SNAPSHOTS.load(Ordering::Relaxed)
}

impl Snapshot {
    fn new(
        terms: Vec<(f32, Gradient)>,
        error: Option<Box<ColorSamples>>,
        parent: Option<SnapshotParent>,
    ) -> Self {
        let id = SNAPSHOTS.fetch_add(1, Ordering::Relaxed) + 1;
        Self(Arc::new(SnapshotInner {
            id,
            terms,
            error,
            parent,
        }))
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

    /// When this snapshot was formed by folding newly frozen gradients
    /// onto an immediately preceding snapshot, returns
    /// `(parent_id, parent_weight, added)`.
    ///
    /// Renderers that still hold `parent_id`'s raster for the same
    /// gradient box and scale can composite `parent_weight * parent +
    /// Σ(weight * gradient)` over its cached tiles instead of
    /// re-rasterising every entry of [`terms`](Self::terms).
    #[must_use]
    #[allow(clippy::type_complexity)]
    pub fn parent(&self) -> Option<(u64, f32, &[(f32, Gradient)])> {
        self.0
            .parent
            .as_ref()
            .map(|parent| (parent.id, parent.weight, &*parent.added))
    }
}

impl Snapshot {
    /// Stands in for a body being replaced; never shown, never counted.
    fn placeholder() -> Self {
        Self(Arc::new(SnapshotInner {
            id: 0,
            terms: Vec::new(),
            error: None,
            parent: None,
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
            terms: Arc::from([(1.0, MixTerm::Snapshot(Snapshot::new(terms, None, None)))]),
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

    /// Whether two mixes have bitwise-equal weights and terms in the same order
    /// (suitable for cache keys).
    #[must_use]
    pub fn exact_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.terms, &other.terms)
            || (self.terms.len() == other.terms.len()
                && self
                    .terms
                    .iter()
                    .zip(other.terms.iter())
                    .all(|((wa, ta), (wb, tb))| wa.to_bits() == wb.to_bits() && ta.exact_eq(tb)))
    }

    /// Feeds every weight and term to `state`, consistently with
    /// [`exact_eq`](Self::exact_eq).
    pub fn hash_exact<H: Hasher>(&self, state: &mut H) {
        self.terms.len().hash(state);
        for (weight, term) in self.terms.iter() {
            weight.to_bits().hash(state);
            term.hash_exact(state);
        }
    }
}

impl MixTerm {
    /// Whether two mix terms are bitwise identical (suitable for cache keys).
    #[must_use]
    pub fn exact_eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Gradient(a), Self::Gradient(b)) => a.exact_eq(b),
            (Self::Snapshot(a), Self::Snapshot(b)) => Arc::ptr_eq(&a.0, &b.0),
            _ => false,
        }
    }

    /// Feeds this term to `state`, consistently with
    /// [`exact_eq`](Self::exact_eq).
    pub fn hash_exact<H: Hasher>(&self, state: &mut H) {
        match self {
            Self::Gradient(gradient) => {
                0_u8.hash(state);
                gradient.hash_exact(state);
            }
            Self::Snapshot(snapshot) => {
                1_u8.hash(state);
                snapshot.id().hash(state);
            }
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

impl Default for GradientMix {
    /// An empty cross-fade with no terms (paints nothing).
    fn default() -> Self {
        Self {
            terms: Arc::from([]),
        }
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

/// How [`Motion::to_with`] animates a [`Gradient`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct GradientAnimation {
    /// The gradient box, when known: keywords whose geometry depends on it
    /// (`to <corner>`, radial size keywords, a circle's percentage radius)
    /// then convert to explicit lengths (§7.4) and interpolate. Without
    /// it, two such keywords that differ cross-fade instead.
    pub reference: Option<Size>,
    /// The space stop colours move through.
    pub stops: ColorAnimation,
}

impl Target for Gradient {
    type Output = GradientMix;
    type Options = GradientAnimation;

    fn animate(
        self,
        motion: &Motion,
        key: MotionKey,
        curve: &Curve,
        options: GradientAnimation,
    ) -> Anim<GradientMix> {
        motion
            .structured(
                key,
                curve,
                Animated {
                    gradient: self,
                    options,
                },
            )
            .0
    }
}

impl crate::Playable for Gradient {
    type Output = GradientMix;

    fn play(
        motion: &Motion,
        key: MotionKey,
        curve: &Curve,
        from: Self,
        to: Self,
    ) -> Anim<GradientMix> {
        motion.play_structured(key, curve, |existing: Option<&Animated>| {
            let options = existing
                .map(|existing| existing.options.clone())
                .unwrap_or_default();
            (
                Animated {
                    gradient: from,
                    options: options.clone(),
                },
                Animated {
                    gradient: to,
                    options,
                },
            )
        })
    }

    fn enter(
        motion: &Motion,
        key: MotionKey,
        curve: &Curve,
        from: Self,
        to: Self,
    ) -> Anim<GradientMix> {
        motion.enter_structured(
            key,
            curve,
            &Animated {
                gradient: from,
                options: GradientAnimation::default(),
            },
            |existing: Option<&Animated>| Animated {
                gradient: to,
                options: existing
                    .map(|existing| existing.options.clone())
                    .unwrap_or_default(),
            },
        )
    }

    fn retire(motion: &Motion, key: MotionKey, curve: &Curve, to: Self) -> Anim<GradientMix> {
        motion.retire_structured(key, curve, |existing: Option<&Animated>| Animated {
            gradient: to,
            options: existing
                .map(|existing| existing.options.clone())
                .unwrap_or_default(),
        })
    }

    fn get(motion: &Motion, key: MotionKey) -> Option<Anim<GradientMix>> {
        motion.get_structured::<Animated>(key)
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
pub(super) enum Geometry {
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
pub(super) enum RadialSize {
    Radii(LengthPercentage, LengthPercentage, bool),
    /// A size that needs the box to be lengths, and no box.
    Fixed(Ending),
}

/// Which gradients correspond (§7.4): what must be equal.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Family {
    kind: u8,
    pub(super) repeating: bool,
    pub(super) method: (ColorSpace, HueMethod),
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
pub(super) struct Explicit {
    pub(super) family: Family,
    pub(super) geometry: Geometry,
    pub(super) colors: Vec<StopColor>,
    /// Per stop, its position as authored; `None` where omitted (the
    /// fix-up places it when the gradient is drawn). Empty for a list
    /// mixing lengths and percentages: those positions are always read as
    /// authored.
    pub(super) specified: Vec<Option<LengthPercentage>>,
    /// Per interval, its hint as authored.
    pub(super) authored_hints: Vec<Option<LengthPercentage>>,
    /// Images 4 §3.5.3's fix-up of the list in symbolic lengths: every
    /// position filled and a hint per interval (its midpoint where none is
    /// authored). What a position or hint authored on one end only, or a
    /// stop copied a period on, interpolates from or to.
    pub(super) positions: Vec<LengthPercentage>,
    pub(super) hints: Vec<LengthPercentage>,
    /// (some position px-only, some %-only, some both).
    pub(super) units: (bool, bool, bool),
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

/// Stop colours; specified positions and hints; their fix-up; units
/// (px-only, %-only, both).
struct ExplicitStops {
    colors: Vec<StopColor>,
    specified: Vec<Option<LengthPercentage>>,
    authored_hints: Vec<Option<LengthPercentage>>,
    positions: Vec<LengthPercentage>,
    hints: Vec<LengthPercentage>,
    units: (bool, bool, bool),
}

/// The stop list as authored, and its fix-up in symbolic lengths.
fn explicit_stops(gradient: &Gradient) -> ExplicitStops {
    let mut specified: Vec<Option<LengthPercentage>> = Vec::new();
    let mut colors = Vec::new();
    let mut authored_hints: Vec<Option<LengthPercentage>> = Vec::new();
    let mut units = (false, false, false);
    for item in gradient.items() {
        match item {
            Item::Stop { color, at } => {
                if let Some(LineOffset { length: at, .. }) = at {
                    match (at.has_length(), at.has_percentage()) {
                        (true, true) => units.2 = true,
                        (true, false) => units.0 = true,
                        (false, true) => units.1 = true,
                        (false, false) => {}
                    }
                }
                if !specified.is_empty() {
                    authored_hints.resize(specified.len(), None);
                }
                specified.push(at.as_ref().map(|at| at.length.clone()));
                colors.push(*color);
            }
            Item::Hint(LineOffset { length: at, .. }) => {
                if !specified.is_empty() {
                    authored_hints.resize(specified.len() - 1, None);
                    authored_hints.push(Some(at.clone()));
                }
            }
        }
    }
    authored_hints.resize(specified.len().saturating_sub(1), None);
    // A list that already mixes units switches discretely to every other
    // gradient. Its placement never moves, even when a change of animation
    // options moves geometry or colour: the ordinary resolver places it.
    if mixes_units(units, units)
        && specified
            .iter()
            .chain(&authored_hints)
            .flatten()
            .all(LengthPercentage::is_finite)
    {
        return ExplicitStops {
            colors,
            specified: Vec::new(),
            authored_hints: Vec::new(),
            positions: Vec::new(),
            hints: Vec::new(),
            units,
        };
    }
    let (positions, hints) = fix_up_positions(&specified, &authored_hints);
    ExplicitStops {
        colors,
        specified,
        authored_hints,
        positions,
        hints,
        units,
    }
}

/// Images 4 §3.5.3 in symbolic lengths: the positions of `specified`
/// (with `authored` hints) as the fix-up places them, and a hint per
/// interval (its midpoint where none is authored).
fn fix_up_positions(
    specified: &[Option<LengthPercentage>],
    authored: &[Option<LengthPercentage>],
) -> (Vec<LengthPercentage>, Vec<LengthPercentage>) {
    let count = specified.len();
    let mut positions = specified.to_vec();
    let mut hints = authored.to_vec();
    if count > 0 {
        // Step 1: a first or last stop without a position is at 0% or 100%.
        if positions[0].is_none() {
            positions[0] = Some(LengthPercentage::ZERO);
        }
        if positions[count - 1].is_none() {
            positions[count - 1] = Some(LengthPercentage::fraction(1.0));
        }
        // Step 2: every position, a stop's or a hint's, no smaller than any
        // before it.
        let mut largest = PositionMax::default();
        for (i, at) in positions.iter_mut().enumerate() {
            if let Some(at) = at {
                *at = largest.include(at.clone());
            }
            if let Some(Some(hint)) = hints.get_mut(i) {
                *hint = largest.include(hint.clone());
            }
        }
        // Step 3: runs without positions spaced evenly between their
        // positioned neighbours (a hint counts as one).
        let mut index = 1;
        while index < count {
            if positions[index].is_some() {
                index += 1;
                continue;
            }
            let start = index;
            let from = hints[start - 1]
                .as_ref()
                .or(positions[start - 1].as_ref())
                .expect("a positioned stop or hint precedes the run")
                .clone();
            let to = loop {
                index += 1;
                if let Some(anchor) = hints[index - 1].as_ref().or(positions[index].as_ref()) {
                    break anchor.clone();
                }
            };
            let intervals = (index - start + 1) as f32;
            for (j, slot) in positions[start..index].iter_mut().enumerate() {
                let share = (j + 1) as f32 / intervals;
                *slot = Some(super::interpolate::lerp_lp(&from, &to, share));
            }
        }
    }
    let positions: Vec<LengthPercentage> = positions
        .into_iter()
        .map(Option::unwrap_or_default)
        .collect();
    let hints = hints
        .into_iter()
        .enumerate()
        .map(|(i, hint)| {
            hint.unwrap_or_else(|| {
                super::interpolate::lerp_lp(&positions[i], &positions[i + 1], 0.5)
            })
        })
        .collect();
    (positions, hints)
}

/// Most operands a symbolic fix-up maximum keeps: past it, a position
/// stands in for itself (unclamped). The fix-up when drawn still clamps it,
/// so only a stand-in of a list with that many mutually unordered earlier
/// positions (lengths against percentages) is inexact.
const MAX_CANDIDATES: usize = 32;

/// The prefix maximum over nonnegative line lengths, keeping only the
/// operands that can win: a list of percentages with pixel hints needs at
/// most the greatest of each unit.
#[derive(Default)]
struct PositionMax {
    candidates: Vec<(LengthPercentage, Option<Offset>)>,
}

impl PositionMax {
    fn include(&mut self, at: LengthPercentage) -> LengthPercentage {
        let offset = ordering_offset(&at);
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
        }
        if self.candidates.len() >= MAX_CANDIDATES {
            return at;
        }
        self.candidates.push((at, offset));
        self.value()
    }

    fn value(&self) -> LengthPercentage {
        match &self.candidates[..] {
            [(only, _)] => only.clone(),
            many => LengthPercentage::max(many.iter().map(|(value, _)| value.clone())),
        }
    }
}

/// A reference box whose dimensions can convert geometry keywords: finite
/// and strictly positive on both axes.
fn valid_reference(reference: Option<Size>) -> Option<Size> {
    reference.filter(|size| {
        size.width.is_finite() && size.height.is_finite() && size.width > 0.0 && size.height > 0.0
    })
}

pub(super) fn explicit(gradient: &Gradient, reference: Option<Size>) -> Explicit {
    let reference = valid_reference(reference);
    let stops = explicit_stops(gradient);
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
        family: family_of(gradient, &geometry, stops.colors.len()),
        geometry,
        colors: stops.colors,
        specified: stops.specified,
        authored_hints: stops.authored_hints,
        positions: stops.positions,
        hints: stops.hints,
        units: stops.units,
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
        ending => match valid_reference(reference) {
            Some(size) => {
                let centre = [
                    shape.center().x.resolve_wide(f64::from(size.width)),
                    shape.center().y.resolve_wide(f64::from(size.height)),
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

/// §7.4's third constraint, over both lists: a position with both a
/// length and a percentage, or lengths on one and percentages on another.
pub(super) fn mixes_units(a: (bool, bool, bool), b: (bool, bool, bool)) -> bool {
    let px = a.0 || b.0;
    let pct = a.1 || b.1;
    a.2 || b.2 || (px && pct)
}

pub(super) fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// A length's displayed value.
fn now(leaves: &Leaves<'_>, state: &LpState) -> LengthPercentage {
    LengthPercentage::read(state, &Live_Now(leaves))
}

/// A stop list through a cycle: positions and hints as authored (`None`
/// omitted), and the fix-up's stand-ins for each.
#[derive(Debug, Clone)]
pub(super) struct Placement {
    pub(super) at: Vec<Option<LengthPercentage>>,
    pub(super) hints: Vec<Option<LengthPercentage>>,
    pub(super) stand_ins: Vec<LengthPercentage>,
    pub(super) stand_in_hints: Vec<LengthPercentage>,
}

/// The stop list of `form` indexed through `count` stops: as authored when
/// `count` is its own; for a repeating list's common cycle, stop k is stop
/// k mod n shifted by ⌊k/n⌋ periods (§7.4), every position explicit (a
/// shift needs one) and each authored hint shifted with its interval.
///
/// `None` when that list is not representable: the period, or a position
/// it shifts, past `f32` (each formed in `f64` and rounded once, so only
/// a value itself past `f32` counts). A period past `f32` draws as not
/// repeating (`resolve`), and such a cycle has no copies to show.
pub(super) fn cycle(form: &Explicit, count: usize) -> Option<Placement> {
    let n = form.colors.len();
    if n == 0 || count == n || form.positions.is_empty() {
        return Some(Placement {
            at: form.specified.clone(),
            hints: form.authored_hints.clone(),
            stand_ins: form.positions.clone(),
            stand_in_hints: form.hints.clone(),
        });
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
    let stand_ins: Vec<_> = (0..count)
        .map(|k| shifted(&form.positions[k % n], (k / n) as f32))
        .collect();
    let stand_in_hints: Vec<_> = (0..count.saturating_sub(1))
        .map(|k| {
            let i = k % n;
            if i + 1 < n {
                shifted(&form.hints[i], (k / n) as f32)
            } else {
                super::interpolate::lerp_lp(&stand_ins[k], &stand_ins[k + 1], 0.5)
            }
        })
        .collect();
    let hints = (0..count.saturating_sub(1))
        .map(|k| {
            let i = k % n;
            form.authored_hints
                .get(i)
                .and_then(Option::as_ref)
                .map(|hint| shifted(hint, (k / n) as f32))
        })
        .collect();
    let finite = stand_ins.iter().all(LengthPercentage::is_finite)
        && stand_in_hints.iter().all(LengthPercentage::is_finite);
    finite.then(|| Placement {
        at: stand_ins.iter().cloned().map(Some).collect(),
        hints,
        stand_ins,
        stand_in_hints,
    })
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

/// Holds the exact pre-delay stop colour while a positive curve delay runs
/// before a carried missing component becomes visible.
#[derive(Debug, Clone, Copy)]
struct PendingColorDelay {
    before: StopColor,
    gate: Leaf,
}

/// A one-shot gate curve that holds `0.0` during `delay` and flips to `1.0`
/// the instant `delay` elapses.
fn delay_gate_curve(delay: Duration) -> Curve {
    Curve::ease(TimingFunction::STEP_START, Duration::ZERO).delayed(delay)
}

#[derive(Debug, Clone)]
struct StopColorState {
    color: [Leaf; 4],
    space: LeafSpace,
    missing: [bool; 4],
    pending_delay: Option<PendingColorDelay>,
}

/// A stop's planned colour retarget, together with its pre-delay colour when
/// carrying forward a missing component must wait for a positive curve delay.
#[derive(Debug, Clone, Copy)]
struct PlannedStopColor {
    plan: ColorPlan,
    delay_before: Option<StopColor>,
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
    /// Per stop, its position; `None` while omitted (CSS Images 4 §7.4
    /// interpolates positions as specified: an omitted one is placed by
    /// the fix-up, §3.5.3, when the gradient is drawn). Empty for discrete
    /// placement, which stays in `target.items`.
    positions: Vec<Option<LpState>>,
    /// Per interval, its hint; `None` while implicit (the midpoint).
    hints: Vec<Option<LpState>>,
    /// Whether the target authors each position and hint: one it does not
    /// author moves to the fix-up's stand-in, and becomes omitted again
    /// once the placement rests.
    authored_at: Vec<bool>,
    authored_hint: Vec<bool>,
    options: GradientAnimation,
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
        let colors: Vec<(LeafSpace, [f32; 4], [bool; 4])> = form
            .colors
            .iter()
            .map(|color| {
                let space = leaf_space(options.stops, color.is_legacy(), color.is_legacy());
                let (values, missing) = rest_leaves(color, space.space);
                (space, values, missing)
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
                .all(|(_, values, _)| values.iter().all(|v| v.is_finite()));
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
            .map(|(space, values, missing)| StopColorState {
                color: values.map(|v| leaves.rest(v)),
                space,
                missing,
                pending_delay: None,
            })
            .collect();
        Some(Self {
            target: target.clone(),
            units: form.units,
            family: form.family.clone(),
            geometry,
            stops,
            positions: form
                .specified
                .iter()
                .map(|at| at.as_ref().map(|at| at.rest(leaves)))
                .collect(),
            hints: form
                .authored_hints
                .iter()
                .map(|hint| hint.as_ref().map(|hint| hint.rest(leaves)))
                .collect(),
            authored_at: form.specified.iter().map(Option::is_some).collect(),
            authored_hint: form.authored_hints.iter().map(Option::is_some).collect(),
            options,
        })
    }

    fn release(self, leaves: &mut Leaves<'_>) {
        for leaf in self.leaves() {
            leaves.release(leaf);
        }
    }

    /// The target's authored stop colours, in stop order.
    fn authored_colors(&self) -> Vec<StopColor> {
        self.target
            .items()
            .iter()
            .filter_map(|item| match item {
                Item::Stop { color, .. } => Some(*color),
                Item::Hint(_) => None,
            })
            .collect()
    }

    /// Refreshes any settled stop whose [`LeafSpace`] came from an earlier
    /// transition (e.g. Display-P3 → legacy sRGB leaving Oklab behind) back
    /// to its authored colour's own space, re-seating its leaves there so a
    /// subsequent transition behaves identically to a fresh key.
    fn refresh_settled_stops(&mut self, leaves: &mut Leaves<'_>) {
        let authored = self.authored_colors();
        if authored.len() != self.stops.len() {
            return;
        }
        for (stop, color) in self.stops.iter_mut().zip(&authored) {
            if stop.pending_delay.is_some()
                || !stop
                    .color
                    .iter()
                    .all(|&leaf| leaves.rests_at_declaration(leaf))
            {
                continue;
            }
            let space = leaf_space(self.options.stops, color.is_legacy(), color.is_legacy());
            let (values, missing) = rest_leaves(color, space.space);
            if space == stop.space && missing == stop.missing {
                continue;
            }
            if !values.iter().all(|v| v.is_finite()) {
                continue;
            }
            for (&leaf, value) in stop.color.iter().zip(values) {
                leaves.reseat(leaf, value, 0.0, value);
            }
            stop.space = space;
            stop.missing = missing;
            leaves.mutated = true;
        }
    }

    /// Every leaf it holds (the LP states' included).
    /// Every length's retired expression nodes (coefficient at rest at
    /// exactly 0) go, as a length animated alone prunes them: geometry,
    /// stop positions and hints alike.
    fn prune_expressions(&mut self, leaves: &mut Leaves<'_>) {
        for stop in &mut self.stops {
            if let Some(delay) = stop.pending_delay
                && leaves.rests_at(delay.gate, 1.0)
            {
                leaves.release(delay.gate);
                stop.pending_delay = None;
            }
        }
        self.refresh_settled_stops(leaves);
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
        for at in self.positions.iter_mut().chain(&mut self.hints).flatten() {
            prune(at, leaves);
        }
        self.release_unauthored(leaves);
    }

    /// The placement's leaves: every position's and hint's.
    fn placement_leaves(&self) -> Vec<Leaf> {
        let mut out = Vec::new();
        for at in self.positions.iter().chain(&self.hints).flatten() {
            at.collect(&mut out);
        }
        out
    }

    /// Once the placement rests, a position or hint its target does not
    /// author goes back to omitted: it rests at the fix-up's stand-in, so
    /// it draws the same either way.
    fn release_unauthored(&mut self, leaves: &mut Leaves<'_>) {
        let departing = |states: &[Option<LpState>], authored: &[bool]| {
            states
                .iter()
                .zip(authored)
                .any(|(state, authored)| state.is_some() && !authored)
        };
        if !departing(&self.positions, &self.authored_at)
            && !departing(&self.hints, &self.authored_hint)
        {
            return;
        }
        if !self
            .placement_leaves()
            .iter()
            .all(|&leaf| leaves.rests_at_declaration(leaf))
        {
            return;
        }
        for (states, authored) in [
            (&mut self.positions, &self.authored_at),
            (&mut self.hints, &self.authored_hint),
        ] {
            for (state, &authored) in states.iter_mut().zip(authored) {
                if !authored && let Some(state) = state.take() {
                    state.release(leaves);
                }
            }
        }
        leaves.mutated = true;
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
        for at in self.positions.iter().flatten() {
            lp(at, &mut out);
        }
        for stop in &self.stops {
            out.extend(stop.color);
            if let Some(delay) = stop.pending_delay {
                out.push(delay.gate);
            }
        }
        for hint in self.hints.iter().flatten() {
            lp(hint, &mut out);
        }
        out
    }

    /// Whether `form` corresponds (§7.4), and is reachable from here.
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

    /// The fix-up's stand-ins for the placement shown now: every position
    /// and a hint per interval (§3.5.3 of the shown positions).
    fn shown_stand_ins(
        &self,
        leaves: &Leaves<'_>,
    ) -> (Vec<LengthPercentage>, Vec<LengthPercentage>) {
        let shown = |states: &[Option<LpState>]| -> Vec<Option<LengthPercentage>> {
            states
                .iter()
                .map(|state| state.as_ref().map(|state| now(leaves, state)))
                .collect()
        };
        fix_up_positions(&shown(&self.positions), &shown(&self.hints))
    }

    /// Materialises `count` stops of a repeating state (a multiple of its
    /// own): every omitted position becomes explicit at its displayed
    /// stand-in, and stop k becomes stop k mod n shifted by ⌊k/n⌋ periods,
    /// at the displayed position with the velocity the copy implies; an
    /// authored hint is copied with its interval.
    ///
    /// `false`, the state unchanged, when that is not representable: the
    /// displayed period, a copy's position (or a hint's), or a velocity
    /// the copy implies, past `f32` — each formed in `f64` and rounded
    /// once. Nothing is published before it is all checked: the leaves
    /// made for the copies go again.
    #[must_use]
    fn expand(&mut self, count: usize, leaves: &mut Leaves<'_>) -> bool {
        let n = self.stops.len();
        if n == 0 || count == n || self.positions.is_empty() {
            return true;
        }
        // Copies made so far, released if one is not representable.
        let mut made: Vec<LpState> = Vec::new();
        let mut positions: Vec<LpState> = Vec::with_capacity(count);
        if self.positions.iter().any(Option::is_none) {
            let (stand_ins, _) = self.shown_stand_ins(leaves);
            for (state, stand_in) in self.positions.iter().zip(stand_ins) {
                positions.push(if let Some(state) = state {
                    state.clone()
                } else {
                    let state = stand_in.rest(leaves);
                    made.push(state.clone());
                    state
                });
            }
        } else {
            positions.extend(self.positions.iter().flatten().cloned());
        }
        let period = now(leaves, &positions[n - 1]) - now(leaves, &positions[0]);
        let mut fits =
            period.is_finite() && positions.iter().all(|state| now(leaves, state).is_finite());
        for k in n..count {
            if !fits {
                break;
            }
            let turns = (k / n) as f32;
            match copy(
                &positions[k % n],
                turns,
                &period,
                &positions,
                n,
                &mut made,
                leaves,
            ) {
                Some(at) => positions.push(at),
                None => fits = false,
            }
        }
        let mut hints = self.hints.clone();
        for k in n - 1..count - 1 {
            if !fits {
                break;
            }
            let i = k % n;
            let hint = match self.hints.get(i) {
                Some(Some(source)) if i + 1 < n => {
                    let copied = copy(
                        source,
                        (k / n) as f32,
                        &period,
                        &positions,
                        n,
                        &mut made,
                        leaves,
                    );
                    if copied.is_none() {
                        fits = false;
                    }
                    copied
                }
                _ => None,
            };
            hints.push(hint);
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
            stop.pending_delay = None;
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
        self.positions = positions.into_iter().map(Some).collect();
        self.hints = hints;
        true
    }

    /// Plans every stop's colour retarget across `count` stops, refreshing any
    /// stop that rests on its authored colour in a stale leaf space and
    /// preserving any still-gated pre-delay colour.
    fn plan_stop_colors(
        &self,
        colors: &[StopColor],
        count: usize,
        leaves: &Leaves<'_>,
    ) -> Option<Vec<PlannedStopColor>> {
        let n = self.stops.len();
        let authored = self.authored_colors();
        let delayed = !leaves.curve().delay().hold().is_zero();
        let mut plans = Vec::with_capacity(count);
        for (k, color) in colors.iter().cycle().take(count).enumerate() {
            let source = &self.stops[k % n];
            let gated_before = source
                .pending_delay
                .filter(|delay| leaves.value(delay.gate) < 0.5)
                .map(|delay| delay.before);
            let settled_authored = gated_before.or_else(|| {
                (!authored.is_empty()
                    && source
                        .color
                        .iter()
                        .all(|&leaf| leaves.rests_at_declaration(leaf)))
                .then(|| authored[k % authored.len()])
            });
            let (plan, before) = if let Some(settled) = settled_authored {
                (
                    plan_settled_color(&settled, color, self.options.stops)?,
                    settled,
                )
            } else {
                let plan = plan_color(
                    &source.color,
                    source.space,
                    source.missing,
                    color,
                    self.options.stops,
                    leaves,
                )?;
                let before = color_of(
                    source.space,
                    source.color.map(|leaf| leaves.value(leaf)),
                    source.missing,
                );
                (plan, before)
            };
            let delay_before = (delayed && plan.fills_visible_missing()).then_some(before);
            plans.push(PlannedStopColor { plan, delay_before });
        }
        Some(plans)
    }

    fn collect_delay_gates(&self, out: &mut Vec<Leaf>) {
        for stop in &self.stops {
            if let Some(delay) = stop.pending_delay {
                out.push(delay.gate);
            }
        }
    }

    fn apply_stop_colors(&mut self, plans: Vec<PlannedStopColor>, leaves: &mut Leaves<'_>) {
        let delay = leaves.curve().delay().hold();
        for (stop, planned) in self.stops.iter_mut().zip(plans) {
            if let Some(old) = stop.pending_delay.take() {
                leaves.release(old.gate);
            }
            apply_color(
                &stop.color,
                &mut stop.space,
                &mut stop.missing,
                planned.plan,
                leaves,
            );
            if let Some(before) = planned.delay_before {
                stop.pending_delay = Some(PendingColorDelay {
                    before,
                    gate: leaves.enter_with(&delay_gate_curve(delay), 0.0, 1.0),
                });
            }
        }
    }

    fn restart_delay_gates(&mut self, leaves: &mut Leaves<'_>) {
        let delay = leaves.curve().delay().hold();
        for stop in &mut self.stops {
            let Some(pending) = stop.pending_delay else {
                continue;
            };
            let still_gated = leaves.value(pending.gate) < 0.5;
            leaves.release(pending.gate);
            if still_gated && !delay.is_zero() {
                stop.pending_delay = Some(PendingColorDelay {
                    before: pending.before,
                    gate: leaves.enter_with(&delay_gate_curve(delay), 0.0, 1.0),
                });
            } else {
                stop.pending_delay = None;
            }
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
        let Some(placement) = cycle(form, count) else {
            return false;
        };
        // Every hint that either end authors is an item while it moves.
        let hint_count = (0..count.saturating_sub(1))
            .filter(|&k| {
                placement.hints.get(k).is_some_and(Option::is_some)
                    || self.hints.get(k % n.max(1)).is_some_and(Option::is_some)
            })
            .count();
        if count + hint_count > MAX_ITEMS {
            return false;
        }
        let Some(plans) = self.plan_stop_colors(&form.colors, count, leaves) else {
            return false;
        };
        if !self.expand(count, leaves) {
            return false;
        }
        // CSS Images 4 §7.4: positions interpolate as specified. One end's
        // omitted position (or implicit hint) is the fix-up's stand-in for
        // it: the target's when the target omits it, the one shown now when
        // the state does.
        let entering = self
            .positions
            .iter()
            .zip(&placement.at)
            .chain(self.hints.iter().zip(&placement.hints))
            .any(|(state, to)| state.is_none() && to.is_some());
        let shown = entering.then(|| self.shown_stand_ins(leaves));
        // A hint entering between two explicit stops moves as the midpoint
        // it replaces: the mean of their motions.
        let hint_motions: Vec<Option<Moving>> = (0..self.hints.len())
            .map(|k| {
                let entering =
                    self.hints[k].is_none() && placement.hints.get(k).is_some_and(Option::is_some);
                match (entering, self.positions.get(k), self.positions.get(k + 1)) {
                    (true, Some(Some(a)), Some(Some(b))) => {
                        Some(Moving::of(a, leaves).combine(0.5, &Moving::of(b, leaves), 0.5))
                    }
                    _ => None,
                }
            })
            .collect();
        let retarget_slots = |states: &mut Vec<Option<LpState>>,
                              to: &[Option<LengthPercentage>],
                              stand_ins: &[LengthPercentage],
                              shown: Option<&Vec<LengthPercentage>>,
                              motions: &[Option<Moving>],
                              leaves: &mut Leaves<'_>| {
            for (i, slot) in states.iter_mut().enumerate() {
                let to = to.get(i).cloned().flatten();
                *slot = match (slot.take(), to) {
                    (Some(mut state), to) => {
                        to.as_ref()
                            .or(stand_ins.get(i))
                            .expect("a stand-in per slot")
                            .retarget(&mut state, leaves);
                        Some(state)
                    }
                    (None, Some(to)) => {
                        let from = &shown.expect("stand-ins of the shown placement")[i];
                        let mut state = from.rest(leaves);
                        if let Some(Some(motion)) = motions.get(i) {
                            // Past `f32`, it enters at rest.
                            let _ = motion.apply(&state, leaves);
                        }
                        to.retarget(&mut state, leaves);
                        Some(state)
                    }
                    (None, None) => None,
                };
            }
        };
        if !self.positions.is_empty() {
            retarget_slots(
                &mut self.positions,
                &placement.at,
                &placement.stand_ins,
                shown.as_ref().map(|s| &s.0),
                &[],
                leaves,
            );
            retarget_slots(
                &mut self.hints,
                &placement.hints,
                &placement.stand_in_hints,
                shown.as_ref().map(|s| &s.1),
                &hint_motions,
                leaves,
            );
            self.authored_at = placement.at.iter().map(Option::is_some).collect();
            self.authored_hint = placement.hints.iter().map(Option::is_some).collect();
        }
        self.retarget_geometry(&form.geometry, leaves);
        self.apply_stop_colors(plans, leaves);
        self.target = target.clone();
        self.units = form.units;
        self.family = form.family.clone();
        true
    }

    /// Points the geometry's leaves at `to` (of the same shape).
    fn retarget_geometry(&mut self, to: &Geometry, leaves: &mut Leaves<'_>) {
        match (&mut self.geometry, to) {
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

    /// Number of items emitted when reading the animated placement.
    fn placed_item_count(&self) -> usize {
        self.stops.len() + self.hints.iter().flatten().count()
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
        let authored = self.authored_colors();
        let aligned = authored.len() == self.stops.len();
        let color = |i: usize, stop: &StopColorState| {
            if let Some(delay) = stop.pending_delay
                && reader.at(delay.gate) < 0.5
            {
                delay.before
            } else if aligned && at_declaration(&stop.color) {
                authored[i]
            } else {
                color_of(
                    stop.space,
                    stop.color.map(|leaf| reader.at(leaf)),
                    stop.missing,
                )
            }
        };
        let placement = self.placement_leaves();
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
            let lp = |state: &LpState| LineOffset::from(LengthPercentage::read(state, reader));
            for (i, stop) in self.stops.iter().enumerate() {
                if i > 0
                    && let Some(Some(hint)) = self.hints.get(i - 1)
                {
                    items.push(Item::Hint(lp(hint)));
                }
                items.push(Item::Stop {
                    color: color(i, stop),
                    at: self.positions.get(i).and_then(Option::as_ref).map(lp),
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

/// `source` copied `turns` periods on, at its displayed position, moving
/// as it does plus the period's own motion; its state into `made`. `None`
/// when the position or a velocity is past `f32`.
fn copy(
    source: &LpState,
    turns: f32,
    period: &LengthPercentage,
    positions: &[LpState],
    n: usize,
    made: &mut Vec<LpState>,
    leaves: &mut Leaves<'_>,
) -> Option<LpState> {
    let value = now(leaves, source).shifted(period, turns);
    if !value.is_finite() {
        return None;
    }
    let state = value.rest(leaves);
    made.push(state.clone());
    copy_motion(
        source,
        &state,
        leaves,
        turns,
        &positions[0],
        &positions[n - 1],
    )
    .then_some(state)
}

/// The interpolation method that uses `space` and `hue`.
pub(super) fn interpolation_of(space: ColorSpace, hue: HueMethod) -> Interpolation {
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

impl Structure for Animated {
    type State = MixState;
    type Output = GradientMix;

    fn rest(&self, leaves: &mut Leaves<'_>) -> MixState {
        let form = explicit(&self.gradient, self.options.reference);
        MixState {
            sampling_state: 1,
            terms: vec![Term {
                weight: leaves.rest(1.0),
                body: body_of(&form, &self.gradient, self.options.clone(), leaves),
            }],
        }
    }

    fn rest_from_output(&self, output: &GradientMix, leaves: &mut Leaves<'_>) -> MixState {
        if output.terms.is_empty() {
            return self.rest(leaves);
        }
        let terms = output
            .terms
            .iter()
            .map(|(weight, term)| Term {
                weight: leaves.rest(*weight),
                body: match term {
                    MixTerm::Gradient(gradient) => {
                        let form = explicit(gradient, self.options.reference);
                        body_of(&form, gradient, self.options.clone(), leaves)
                    }
                    MixTerm::Snapshot(snapshot) => Body::Snapshot(snapshot.clone()),
                },
            })
            .collect();
        MixState {
            sampling_state: 1,
            terms,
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
            let body = body_of(&form, &self.gradient, self.options.clone(), leaves);
            state.terms.push(Term {
                weight: leaves.enter(0.0, 1.0),
                body,
            });
        }
        bound(state, leaves);
    }

    fn timelines(state: &MixState) -> Vec<Leaf> {
        let mut out = Vec::new();
        for term in &state.terms {
            match &term.body {
                Body::Live(live) => live.collect_delay_gates(&mut out),
                Body::Switch(switch) => {
                    out.push(switch.timeline);
                    switch.next.collect_delay_gates(&mut out);
                }
                Body::Snapshot(_) | Body::Whole(_) => {}
            }
        }
        out
    }

    /// A pending switch's timeline comes from the curve: a new curve starts
    /// a new one, from what is shown (a retarget mid-timeline).
    fn restart_timelines(state: &mut MixState, leaves: &mut Leaves<'_>) {
        for term in &mut state.terms {
            // One that has permanently switched already shows its next state for good.
            if let Body::Switch(switch) = &term.body
                && (leaves.rests_at(switch.timeline, 1.0)
                    || (switch.at.is_some()
                        && switch.switched(leaves.value(switch.timeline), leaves.clock)))
            {
                let Body::Switch(switch) =
                    std::mem::replace(&mut term.body, Body::Snapshot(Snapshot::placeholder()))
                else {
                    unreachable!()
                };
                leaves.release(switch.timeline);
                term.body = Body::Live(switch.next);
            }
            match &mut term.body {
                Body::Live(live) => live.restart_delay_gates(leaves),
                Body::Switch(switch) => {
                    let (curve, threshold, after) = timeline(leaves.curve());
                    leaves.release(switch.timeline);
                    switch.timeline = leaves.enter_with(&curve, 0.0, 1.0);
                    switch.threshold = threshold;
                    switch.at = instant(leaves.clock, after);
                    switch.next.restart_delay_gates(leaves);
                }
                Body::Snapshot(_) | Body::Whole(_) => {}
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
                    let rested = body_of(&form, &live.target, live.options.clone(), leaves);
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
        // Decide before releasing anything so the last surviving term is
        // never dropped.
        let total: f32 = state
            .terms
            .iter()
            .map(|term| leaves.value(term.weight).clamp(0.0, 1.0))
            .sum();
        let prunable: Vec<bool> = state
            .terms
            .iter()
            .map(|term| {
                let shown = leaves.value(term.weight).clamp(0.0, 1.0);
                let leaving = leaves.target(term.weight) == 0.0;
                let negligible = total > 0.0 && shown / total <= PRUNE_WEIGHT;
                leaving
                    && (leaves.rests_at(term.weight, 0.0)
                        || (negligible && leaves.rests_at_declaration(term.weight)))
            })
            .collect();
        let preserve = if prunable.iter().all(|&p| p) {
            state
                .terms
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| {
                    leaves
                        .target(a.weight)
                        .total_cmp(&leaves.target(b.weight))
                        .then_with(|| leaves.value(a.weight).total_cmp(&leaves.value(b.weight)))
                })
                .map(|(i, _)| i)
        } else {
            None
        };
        let mut kept = Vec::with_capacity(state.terms.len());
        for (i, (term, prune)) in std::mem::take(&mut state.terms)
            .into_iter()
            .zip(prunable)
            .enumerate()
        {
            if prune && preserve != Some(i) {
                release_term(term, leaves);
            } else {
                kept.push(term);
            }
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
            live.options = target.options.clone();
            live.convert_fixed(reference, leaves);
            if !live.corresponds(form) {
                return (Body::Live(live), false);
            }
            if mixes_units(live.units, form.units) && live.target != target.gradient {
                // §7.4: abrupt, once, on the timeline.
                let shown = live.read(&Live_Now(leaves));
                let Some(next) = Live::rest(form, &target.gradient, target.options.clone(), leaves)
                else {
                    // Not representable leaf by leaf: a cross-fade.
                    return (Body::Live(live), false);
                };
                let (curve, threshold, after) = timeline(leaves.curve());
                let at = instant(leaves.clock, after);
                let timeline = leaves.enter_with(&curve, 0.0, 1.0);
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
                    body_of(form, &target.gradient, target.options.clone(), leaves),
                    true,
                );
            }
            let shown_form = explicit(&switch.shown, reference);
            // The displayed side was held still. Retire the pending side even
            // when this term must fade out, so its obsolete switch cannot fire.
            leaves.release(switch.timeline);
            switch.next.release(leaves);
            let shown = body_of(&shown_form, &switch.shown, target.options.clone(), leaves);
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
        let Some(size) = valid_reference(reference) else {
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
                    // lengths keep that motion, by a central
                    // difference over a millisecond.
                    const DT: f32 = 1e-3;
                    let centre = |reader: &dyn Reader| {
                        [
                            LengthPercentage::read(x, reader).resolve_wide(f64::from(size.width)),
                            LengthPercentage::read(y, reader).resolve_wide(f64::from(size.height)),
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
                        move_px(&a, velocity[0], leaves);
                        move_px(&b, velocity[1], leaves);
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

/// When a weight is outside [0, 1], what is displayed becomes the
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
    // Pinned at zero, a leaving term is gone from the display: exactly
    // nothing. Active terms (whose target is non-zero, e.g. under an
    // anticipation easing dipping <= 0) stay so correspondence matching
    // preserves their spring velocities.
    let mut kept = Vec::with_capacity(state.terms.len());
    for (term, shown) in std::mem::take(&mut state.terms).into_iter().zip(shown) {
        if shown == 0.0 && leaves.target(term.weight) == 0.0 {
            release_term(term, leaves);
        } else {
            kept.push(term);
        }
    }
    state.terms = kept;
}

/// When every non-zero term being folded is a single existing snapshot,
/// reuse it directly instead of allocating and minting a new cache id.
fn reused_snapshot(group: &[Term], shares: &[f32]) -> Option<Snapshot> {
    let mut single = None;
    for (term, &share) in group.iter().zip(shares) {
        if share == 0.0 {
            continue;
        }
        match &term.body {
            Body::Snapshot(snapshot) if single.is_none() => single = Some(snapshot.clone()),
            _ => return None,
        }
    }
    single
}

/// Normalises `(parent_share, added)` so `parent_weight + Σ added == 1.0`,
/// returning [`SnapshotParent`] when the parent share lies strictly inside
/// `(0, 1)` and at least one positive added gradient remains.
fn normalise_parent(
    parent_id: u64,
    parent_share: f32,
    mut added: Vec<(f32, Gradient)>,
) -> Option<SnapshotParent> {
    if added.is_empty() || !parent_share.is_finite() || parent_share <= 0.0 {
        return None;
    }
    let total = f64::from(parent_share) + added.iter().map(|(w, _)| f64::from(*w)).sum::<f64>();
    if !total.is_finite() || total <= 0.0 {
        return None;
    }
    let weight = (f64::from(parent_share) / total) as f32;
    for (w, _) in &mut added {
        *w = (f64::from(*w) / total) as f32;
    }
    added.retain(|(w, _)| w.is_finite() && *w > 0.0);
    (weight.is_finite() && weight > 0.0 && weight < 1.0 && !added.is_empty()).then(|| {
        SnapshotParent {
            id: parent_id,
            weight,
            added: added.into_boxed_slice(),
        }
    })
}

/// At most [`MAX_TERMS`]; the oldest beyond freeze into one snapshot,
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
    let shares: Vec<f32> = weights
        .iter()
        .map(|w| {
            if total > 0.0 {
                w / total
            } else {
                1.0 / group.len() as f32
            }
        })
        .collect();
    let snapshot = if let Some(prev) = reused_snapshot(&group, &shares) {
        prev
    } else {
        let mut terms = Vec::new();
        let mut error = None;
        let mut parent_snapshot: Option<(Snapshot, f32)> = None;
        let mut multiple_snapshots = false;
        let mut added: Vec<(f32, Gradient)> = Vec::new();
        for (term, &share) in group.iter().zip(&shares) {
            if share == 0.0 {
                continue;
            }
            match read_body(&term.body, &Live_Now(leaves)) {
                MixTerm::Gradient(gradient) => {
                    if let Some((weight, _)) = terms.iter_mut().find(|(_, g)| *g == gradient) {
                        *weight += share;
                    } else {
                        terms.push((share, gradient.clone()));
                    }
                    if let Some((weight, _)) = added.iter_mut().find(|(_, g)| *g == gradient) {
                        *weight += share;
                    } else {
                        added.push((share, gradient));
                    }
                }
                MixTerm::Snapshot(snapshot) => {
                    if parent_snapshot.is_some() {
                        multiple_snapshots = true;
                    } else {
                        parent_snapshot = Some((snapshot.clone(), share));
                    }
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
        let parent = match (multiple_snapshots, parent_snapshot) {
            (false, Some((prev, parent_share))) => normalise_parent(prev.id(), parent_share, added),
            _ => None,
        };
        Snapshot::new(terms, error, parent)
    };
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
            body: Body::Snapshot(snapshot),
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
                *pixel = resolved.sample_at(p.map(f64::from), super::Encoding::Linear);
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

    /// The first live term's first hint's pixel leaf (if authored), and its first and
    /// last stops' pixel leaves.
    pub(crate) fn motion_probe(&self) -> (Option<Leaf>, Leaf, Leaf) {
        let live = self.first_live();
        let explicit = |state: &Option<LpState>| state.as_ref().expect("an explicit position").px;
        (
            live.hints[0].as_ref().map(|hint| hint.px),
            explicit(&live.positions[0]),
            explicit(&live.positions[live.positions.len() - 1]),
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
    pub(crate) fn position_states(&self) -> (Vec<Option<LpState>>, Vec<Option<LpState>>) {
        let Some(live) = self.terms.iter().find_map(|term| match &term.body {
            Body::Live(live) => Some(live),
            _ => None,
        }) else {
            return (Vec::new(), Vec::new());
        };
        (live.positions.clone(), live.hints.clone())
    }

    /// Every hint's pixel leaf, in order.
    pub(crate) fn hint_probe(&self) -> Vec<Option<Leaf>> {
        self.first_live()
            .hints
            .iter()
            .map(|hint| hint.as_ref().map(|hint| hint.px))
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
                crate::color::hue_index(stop.space.space).map(|h| stop.color[h])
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
