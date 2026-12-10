//! Filter lists animated function by function (Filter Effects 1 §14.1),
//! every number of every function a leaf of its own spring or ease.
//!
//! - **Correspondence.** A new target corresponds to the state when one's
//!   kinds are a prefix of the other's (`none` being the empty prefix).
//!   Corresponding functions retarget leaf by leaf, keeping position and
//!   velocity; functions the target lacks head for their identities (their
//!   "initial values for interpolation") and keep moving; functions new in
//!   the target enter at their identities, at rest.
//! - **Exact removal.** A function past the target's length, resting at its
//!   identity, is removed: an identity draws nothing (dropping it is
//!   exact), so repeated retargets never grow the state.
//! - **Discrete.** Lists that do not correspond switch abruptly, once, from
//!   what is shown to the target (CSS's 50% rule):
//!   under an ease at progress ½ (CSS), under a spring at the middle of a
//!   monotonic timeline as long as the spring's perceptual duration.
//!   Retargeting back to what is shown cancels the switch; retargeting to a
//!   list that corresponds to what is shown animates from it.
//! - **Clamping.** Leaves are never clamped, so a spring may overshoot; what
//!   a handle reads holds used values (negatives at 0, the four "UAs must
//!   clamp" amounts at 1, colours in range), and a value is settled only
//!   when every leaf is. A target's amounts over 1 clamp before it
//!   is animated to.
//! - **Colours.** A drop shadow's colour moves premultiplied through
//!   [`FilterAnimation::shadow_colors`]: by default CSS `<color>`
//!   interpolation's space, gamma-encoded sRGB for the legacy colours an
//!   `iced::Color` is (the rules gradient stops share).
//! - **Hues** in degrees are never normalised: `hue-rotate(10deg)` to
//!   `hue-rotate(1turn)` passes 185°.
//! - **Exact rest.** A function that reaches its declared target shows it
//!   exactly, as authored. An alternating run that returns to its origin
//!   restores the starting list length, including an empty `none`.

use iced_core::{Color, Vector};

use super::{DropShadow, Filter, FilterKind, FilterList, number, used, with_number};
use crate::color::StopColor;
use crate::engine::Target;
use crate::key::MotionKey;
use crate::structured::{
    ColorAnimation, Leaf, LeafSpace, Leaves, Reader, Structure, apply_color, components, instant,
    leaf_space, plan_color, plan_settled_color, premultiply, read_color, timeline,
};
use crate::track::Curve;
use crate::values::Length;
use crate::{Anim, Motion};

/// How [`Motion::to_with`] animates a [`FilterList`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct FilterAnimation {
    /// The space drop-shadow colours move through: by default CSS
    /// `<color>` interpolation's (gamma-encoded sRGB, premultiplied, for
    /// the legacy colours `iced::Color` holds).
    pub shadow_colors: ColorAnimation,
}

impl Target for FilterList {
    type Output = FilterList;
    type Options = FilterAnimation;

    fn animate(
        self,
        motion: &Motion,
        key: MotionKey,
        curve: &Curve,
        options: FilterAnimation,
    ) -> Anim<FilterList> {
        motion
            .structured(
                key,
                curve,
                Animated {
                    list: self,
                    options,
                },
            )
            .0
    }
}

impl crate::Playable for FilterList {
    type Output = FilterList;

    fn play(
        motion: &Motion,
        key: MotionKey,
        curve: &Curve,
        from: Self,
        to: Self,
    ) -> Anim<FilterList> {
        motion.play_structured(key, curve, |existing: Option<&Animated>| {
            let options = existing
                .map(|existing| existing.options.clone())
                .unwrap_or_default();
            (
                Animated {
                    list: from,
                    options: options.clone(),
                },
                Animated { list: to, options },
            )
        })
    }

    fn enter(
        motion: &Motion,
        key: MotionKey,
        curve: &Curve,
        from: Self,
        to: Self,
    ) -> Anim<FilterList> {
        motion.enter_structured(
            key,
            curve,
            &Animated {
                list: from,
                options: FilterAnimation::default(),
            },
            |existing: Option<&Animated>| Animated {
                list: to,
                options: existing
                    .map(|existing| existing.options.clone())
                    .unwrap_or_default(),
            },
        )
    }

    fn retire(motion: &Motion, key: MotionKey, curve: &Curve, to: Self) -> Anim<FilterList> {
        motion.retire_structured(key, curve, |existing: Option<&Animated>| Animated {
            list: to,
            options: existing
                .map(|existing| existing.options.clone())
                .unwrap_or_default(),
        })
    }

    fn get(motion: &Motion, key: MotionKey) -> Option<Anim<FilterList>> {
        motion.get_structured::<Animated>(key)
    }
}

/// A list and how it animates: what the structured engine holds as the
/// target.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Animated {
    pub(crate) list: FilterList,
    pub(crate) options: FilterAnimation,
}

#[derive(Debug, Clone)]
pub(crate) struct ListState {
    body: Body,
}

#[derive(Debug, Clone)]
enum Body {
    Live(Live),
    Switch(Box<Switch>),
}

/// A pending discrete change: `shown` until the timeline reaches its
/// threshold (or its instant passes), then `next`.
#[derive(Debug, Clone)]
struct Switch {
    shown: FilterList,
    timeline: Leaf,
    threshold: f32,
    /// The engine-clock instant of the switch, computed once.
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

/// A list's functions, leaf by leaf.
#[derive(Debug, Clone)]
struct Live {
    functions: Vec<Function>,
    /// How many functions the target has: those past it head for their
    /// identities and go once they rest.
    target_len: usize,
    /// A length change has progress even if every added function is an identity.
    length_change: Option<LengthChange>,
    options: FilterAnimation,
}

#[derive(Debug, Clone)]
struct LengthChange {
    from: FilterList,
    /// Leaf samples at the start, including padding. Premultiplied colour
    /// leaves can lose authored RGB at zero alpha.
    samples: FilterList,
    progress: Leaf,
}

#[derive(Debug, Clone)]
struct Function {
    kind: FilterKind,
    /// What it shows when every leaf reaches its declaration.
    target: Filter,
    leaves: Numbers,
}

#[derive(Debug, Clone)]
enum Numbers {
    One(Leaf),
    Shadow {
        x: Leaf,
        y: Leaf,
        blur: Leaf,
        color: [Leaf; 4],
        space: LeafSpace,
    },
}

/// The leaves as they are now: what a switch freezes.
struct Now<'a, 'b>(&'a Leaves<'b>);

impl Reader for Now<'_, '_> {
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

impl Function {
    fn rest(filter: Filter, options: &FilterAnimation, leaves: &mut Leaves<'_>) -> Self {
        let leaves_of = match filter {
            Filter::DropShadow(shadow) => {
                let x = leaves.rest(shadow.offset().x);
                let y = leaves.rest(shadow.offset().y);
                let blur = leaves.rest(shadow.blur().to_px());
                let (color, space) = rest_color(shadow.color(), options, leaves);
                Numbers::Shadow {
                    x,
                    y,
                    blur,
                    color,
                    space,
                }
            }
            other => Numbers::One(leaves.rest(number(&other))),
        };
        Self {
            kind: filter.kind(),
            target: filter,
            leaves: leaves_of,
        }
    }

    /// Points the function at `filter` (of its kind), keeping its motion.
    fn retarget(&mut self, filter: Filter, options: &FilterAnimation, leaves: &mut Leaves<'_>) {
        let previous = self.target;
        self.target = filter;
        match (&mut self.leaves, filter) {
            (Numbers::One(leaf), other) => leaves.retarget(*leaf, number(&other)),
            (
                Numbers::Shadow {
                    x,
                    y,
                    blur,
                    color,
                    space,
                },
                Filter::DropShadow(shadow),
            ) => {
                leaves.retarget(*x, shadow.offset().x);
                leaves.retarget(*y, shadow.offset().y);
                leaves.retarget(*blur, shadow.blur().to_px());
                let target = StopColor::from(shadow.color());
                let expected = leaf_space(options.shadow_colors, true, true);
                let plan = if let Filter::DropShadow(prev) = previous
                    && color.iter().all(|&leaf| leaves.rests_at_declaration(leaf))
                    && *space != expected
                {
                    plan_settled_color(
                        &StopColor::from(prev.color()),
                        &target,
                        options.shadow_colors,
                    )
                } else {
                    plan_color(
                        color,
                        *space,
                        [false; 4],
                        &target,
                        options.shadow_colors,
                        leaves,
                    )
                };
                if let Some(plan) = plan {
                    let mut missing = [false; 4];
                    apply_color(color, space, &mut missing, plan, leaves);
                } else {
                    // Not representable leaf by leaf (a leaf past `f32` in
                    // the new space): the colour jumps to the target.
                    for leaf in *color {
                        leaves.release(leaf);
                    }
                    (*color, *space) = rest_color(shadow.color(), options, leaves);
                }
            }
            (Numbers::Shadow { .. }, _) => unreachable!("a shadow retargets to a shadow"),
        }
    }

    fn leaves(&self) -> Vec<Leaf> {
        match &self.leaves {
            Numbers::One(leaf) => vec![*leaf],
            Numbers::Shadow {
                x, y, blur, color, ..
            } => {
                let mut all = vec![*x, *y, *blur];
                all.extend(color);
                all
            }
        }
    }

    fn release(&self, leaves: &mut Leaves<'_>) {
        for leaf in self.leaves() {
            leaves.release(leaf);
        }
    }

    fn at_declaration(&self, reader: &dyn Reader) -> bool {
        self.leaves()
            .iter()
            .all(|leaf| reader.at_declaration(*leaf))
    }

    fn read(&self, reader: &dyn Reader) -> Filter {
        if self.at_declaration(reader) {
            return self.target;
        }
        used(match &self.leaves {
            Numbers::One(leaf) => with_number(self.kind, reader.at(*leaf)),
            Numbers::Shadow {
                x,
                y,
                blur,
                color,
                space,
            } => Filter::DropShadow(
                DropShadow::new(
                    Vector::new(reader.at(*x), reader.at(*y)),
                    read_color(*space, color.map(|l| reader.at(l))),
                )
                .with_blur(Length::px(reader.at(*blur))),
            ),
        })
    }
}

/// Colour leaves resting at `color`, premultiplied in the leaf space the
/// options give a legacy colour.
fn rest_color(
    color: Color,
    options: &FilterAnimation,
    leaves: &mut Leaves<'_>,
) -> ([Leaf; 4], LeafSpace) {
    let space = leaf_space(options.shadow_colors, true, true);
    let (c, alpha) = components(&StopColor::from(color), space.space);
    let values = premultiply(
        space.space,
        c.map(|v| v.unwrap_or(0.0)),
        alpha.unwrap_or(0.0),
    );
    (values.map(|v| leaves.rest(v)), space)
}

impl Live {
    fn rest(list: &FilterList, options: &FilterAnimation, leaves: &mut Leaves<'_>) -> Self {
        Self {
            functions: list
                .filters()
                .iter()
                .map(|f| Function::rest(*f, options, leaves))
                .collect(),
            target_len: list.filters().len(),
            length_change: None,
            options: options.clone(),
        }
    }

    /// Retargets to `list` if it corresponds (§14.1); `false`, nothing
    /// changed, otherwise.
    fn retarget(
        &mut self,
        list: &FilterList,
        options: &FilterAnimation,
        leaves: &mut Leaves<'_>,
    ) -> bool {
        let target = list.filters();
        let from = self.visible_len(&Now(leaves));
        let corresponds = self.functions[..from]
            .iter()
            .zip(target)
            .all(|(f, t)| f.kind == t.kind());
        if !corresponds {
            return false;
        }
        // The interrupted list has only its visible prefix. A new declaration
        // supersedes even a hidden leg of an alternating run.
        let origin = (from != target.len()).then(|| self.read(&Now(leaves)));
        self.truncate(from, leaves);
        if let Some(change) = self.length_change.take() {
            leaves.release(change.progress);
        }
        self.options = options.clone();
        for (i, function) in self.functions.iter_mut().enumerate() {
            let to = target
                .get(i)
                .copied()
                .unwrap_or_else(|| function.kind.identity());
            function.retarget(to, options, leaves);
        }
        for to in target.iter().skip(self.functions.len()) {
            let mut entering = Function::rest(to.kind().identity(), options, leaves);
            entering.retarget(*to, options, leaves);
            self.functions.push(entering);
        }
        self.length_change = origin.map(|from| LengthChange {
            from,
            samples: FilterList::from_used(
                self.functions
                    .iter()
                    .map(|f| f.read(&Now(leaves)))
                    .collect(),
            ),
            progress: leaves.enter(0.0, 1.0),
        });
        self.target_len = target.len();
        true
    }

    fn release(&self, leaves: &mut Leaves<'_>) {
        if let Some(change) = &self.length_change {
            leaves.release(change.progress);
        }
        for function in &self.functions {
            function.release(leaves);
        }
    }

    fn visible_len(&self, reader: &dyn Reader) -> usize {
        let Some(change) = &self.length_change else {
            return self.functions.len();
        };
        let progress = reader.at(change.progress);
        let endpoint = match progress {
            0.0 => change.from.filters().len(),
            1.0 => self.target_len,
            _ => return self.functions.len(),
        };
        // Springs settle leaf by leaf. Keep any suffix whose values have
        // yet to reach identity after the length track arrives.
        let at_declaration = reader.at_declaration(change.progress);
        endpoint
            + self.functions[endpoint..]
                .iter()
                .enumerate()
                .rposition(|(i, f)| {
                    if progress == 0.0 {
                        f.read(reader) != change.samples.filters()[endpoint + i]
                    } else if at_declaration {
                        !f.at_declaration(reader)
                    } else {
                        f.read(reader) != f.kind.identity()
                    }
                })
                .map_or(0, |i| i + 1)
    }

    fn truncate(&mut self, keep: usize, leaves: &mut Leaves<'_>) {
        for function in self.functions.drain(keep..) {
            function.release(leaves);
        }
    }

    /// Refreshes any settled drop-shadow colour whose [`LeafSpace`] came from
    /// an earlier transition back to its authored colour in the space the
    /// current options assign a legacy colour.
    fn refresh_settled_shadows(&mut self, leaves: &mut Leaves<'_>) {
        let expected = leaf_space(self.options.shadow_colors, true, true);
        for function in &mut self.functions {
            let (Filter::DropShadow(shadow), Numbers::Shadow { color, space, .. }) =
                (function.target, &mut function.leaves)
            else {
                continue;
            };
            if *space == expected || !color.iter().all(|&leaf| leaves.rests_at_declaration(leaf)) {
                continue;
            }
            let (c, alpha) = components(&StopColor::from(shadow.color()), expected.space);
            let values = premultiply(
                expected.space,
                c.map(|v| v.unwrap_or(0.0)),
                alpha.unwrap_or(0.0),
            );
            if !values.iter().all(|v| v.is_finite()) {
                continue;
            }
            for (&leaf, value) in color.iter().zip(values) {
                leaves.reseat(leaf, value, 0.0, value);
            }
            *space = expected;
            leaves.mutated = true;
        }
    }

    fn prune(&mut self, leaves: &mut Leaves<'_>) {
        if let Some(change) = &self.length_change
            && leaves.rests_at(change.progress, 1.0)
            && self.functions[self.target_len..]
                .iter()
                .all(|f| f.at_declaration(&Now(leaves)))
        {
            leaves.release(change.progress);
            self.length_change = None;
            self.truncate(self.target_len, leaves);
        }
        self.refresh_settled_shadows(leaves);
    }

    fn read(&self, reader: &dyn Reader) -> FilterList {
        let visible = &self.functions[..self.visible_len(reader)];
        let origin = self
            .length_change
            .as_ref()
            .filter(|change| reader.at(change.progress) == 0.0);
        FilterList::from_used(
            visible
                .iter()
                .enumerate()
                .map(|(i, f)| {
                    let sample = f.read(reader);
                    if let Some(change) = origin
                        && let Some(authored) = change.from.filters().get(i)
                        && sample == change.samples.filters()[i]
                    {
                        *authored
                    } else {
                        sample
                    }
                })
                .collect(),
        )
    }
}

/// A switch from what `live` shows now to `list`.
fn switch(
    live: &Live,
    list: &FilterList,
    options: &FilterAnimation,
    leaves: &mut Leaves<'_>,
) -> Switch {
    let shown = live.read(&Now(leaves));
    let next = Live::rest(list, options, leaves);
    let (curve, threshold, after) = timeline(leaves.curve());
    let at = instant(leaves.clock, after);
    let timeline = leaves.enter_with(&curve, 0.0, 1.0);
    Switch {
        shown,
        timeline,
        threshold,
        at,
        next,
    }
}

impl Structure for Animated {
    type State = ListState;
    type Output = FilterList;

    fn rest(&self, leaves: &mut Leaves<'_>) -> ListState {
        ListState {
            body: Body::Live(Live::rest(&self.list, &self.options, leaves)),
        }
    }

    fn rest_from_output(&self, output: &FilterList, leaves: &mut Leaves<'_>) -> ListState {
        ListState {
            body: Body::Live(Live::rest(output, &self.options, leaves)),
        }
    }

    fn retarget(&self, state: &mut ListState, leaves: &mut Leaves<'_>) {
        match &mut state.body {
            Body::Live(live) => {
                if live.retarget(&self.list, &self.options, leaves) {
                    return;
                }
                let pending = switch(live, &self.list, &self.options, leaves);
                live.release(leaves);
                state.body = Body::Switch(Box::new(pending));
            }
            Body::Switch(pending) => {
                let switched = pending.switched(leaves.value(pending.timeline), leaves.clock);
                leaves.release(pending.timeline);
                if switched {
                    // It has switched: what shows is `next`, live.
                    let next = pending.next.clone();
                    state.body = Body::Live(next);
                    self.retarget(state, leaves);
                    return;
                }
                pending.next.release(leaves);
                // From what is shown: back to it, or on to a list that
                // corresponds to it, animates; anything else switches anew.
                let mut from = Live::rest(&pending.shown, &self.options, leaves);
                if from.retarget(&self.list, &self.options, leaves) {
                    state.body = Body::Live(from);
                } else {
                    let fresh = switch(&from, &self.list, &self.options, leaves);
                    from.release(leaves);
                    state.body = Body::Switch(Box::new(fresh));
                }
            }
        }
    }

    fn timelines(state: &ListState) -> Vec<Leaf> {
        match &state.body {
            Body::Switch(pending) => vec![pending.timeline],
            Body::Live(_) => Vec::new(),
        }
    }

    /// A pending switch's timeline comes from the curve: a new curve starts
    /// a new one; one that has permanently
    /// settled on its next state shows it for good.
    fn restart_timelines(state: &mut ListState, leaves: &mut Leaves<'_>) {
        let Body::Switch(pending) = &mut state.body else {
            return;
        };
        let settled_next = leaves.rests_at(pending.timeline, 1.0)
            || (pending.at.is_some()
                && pending.switched(leaves.value(pending.timeline), leaves.clock));
        leaves.release(pending.timeline);
        if settled_next {
            state.body = Body::Live(pending.next.clone());
            return;
        }
        let (curve, threshold, after) = timeline(leaves.curve());
        pending.timeline = leaves.enter_with(&curve, 0.0, 1.0);
        pending.threshold = threshold;
        pending.at = instant(leaves.clock, after);
    }

    fn prune(state: &mut ListState, leaves: &mut Leaves<'_>) {
        if let Body::Switch(pending) = &state.body
            && leaves.rests_at(pending.timeline, 1.0)
        {
            leaves.release(pending.timeline);
            state.body = Body::Live(pending.next.clone());
        }
        if let Body::Live(live) = &mut state.body {
            live.prune(leaves);
        }
    }

    fn read(state: &ListState, reader: &dyn Reader) -> FilterList {
        match &state.body {
            Body::Live(live) => live.read(reader),
            Body::Switch(pending) => {
                if pending.switched(reader.at(pending.timeline), reader.clock()) {
                    pending.next.read(reader)
                } else {
                    pending.shown.clone()
                }
            }
        }
    }
}
