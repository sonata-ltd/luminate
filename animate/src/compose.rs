//! CSS Animations Level 2 and Web Animations Level 1 composition:
//! [`CompositeOperation`], [`IterationCompositeOperation`], [`Compose`],
//! [`Discrete`], [`AnimationOptions`], [`AnimLayer`], and [`Anim::compose`].

use std::borrow::Borrow;
use std::ops::{Deref, DerefMut};
use std::sync::Arc;

use arc_swap::ArcSwap;
use iced_core::Color;

use crate::engine::{Motion, Playable, Target};
use crate::interpolate::{Interpolate, InterpolateContext};
use crate::key::MotionKey;
use crate::keyframes::Keyframes;
use crate::timeline::{Timeline, TimelineOptions, evaluate_keyframes_composed};
use crate::track::{Curve, Track};
use crate::value::{Anim, Animatable, Driver, Reading, StackDrivers};

/// How an animation's effect value combines with the underlying value (Web
/// Animations Level 1 §5.2.3, CSS Animations Level 2 `animation-composition`).
///
/// A closed CSS keyword set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum CompositeOperation {
    /// The effect value replaces the underlying value (`replace`, the default).
    #[default]
    Replace,
    /// The effect value is added onto the underlying value (`add`).
    ///
    /// For list-valued properties (transforms, filters, shadows), this appends
    /// the effect's functions after the underlying list rather than combining
    /// matching entries component by component.
    Add,
    /// The effect value accumulates onto the underlying value (`accumulate`).
    ///
    /// For list-valued properties, matching functions combine component by
    /// component (with 1-based accumulation for multiplicative parameters such
    /// as scale, brightness, contrast, opacity, and saturate); mismatched lists
    /// fall back to [`Replace`](Self::Replace).
    Accumulate,
}

/// How an animation's value accumulates across repeated iterations (Web
/// Animations Level 1 §5.3.1, `iterationComposite`).
///
/// A closed CSS keyword set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum IterationCompositeOperation {
    /// Each iteration restarts from the authored keyframe values (`replace`,
    /// the default).
    #[default]
    Replace,
    /// Each iteration builds upon the final value of the previous iteration
    /// (`accumulate`), accumulating `iteration` copies of the final keyframe
    /// value onto every keyframe.
    Accumulate,
}

/// A value that supports Web Animations additive and accumulative composition
/// (Web Animations Level 1 §5.2.3, CSS Values and Units Level 4).
///
/// Every [`Animatable`] value implements `Compose` automatically: scalars and
/// geometry types add component by component (saturated in `f64`), and
/// [`Color`] adds in premultiplied sRGB with alpha clamped to `0.0..=1.0`.
/// Types whose CSS specification defines only discrete or non-additive
/// behaviour inherit the default implementations, which fall back to
/// [`CompositeOperation::Replace`] (`self.clone()`).
pub trait Compose: Interpolate {
    /// Combines `self` (the effect value) additively onto `underlying` (CSS
    /// `composite: add`).
    ///
    /// Defaults to [`CompositeOperation::Replace`] (`self.clone()`).
    #[must_use]
    fn add(&self, _underlying: &Self, _cx: &InterpolateContext) -> Self {
        self.clone()
    }

    /// Accumulates `count` copies of `underlying` onto `self` (CSS
    /// `composite: accumulate` with `count = 1`, and
    /// `iterationComposite: accumulate` with `count = iteration`).
    ///
    /// When `count == 0`, returns `self.clone()`. Defaults to
    /// [`CompositeOperation::Replace`] (`self.clone()`).
    #[must_use]
    fn accumulate(&self, _underlying: &Self, _count: u32, _cx: &InterpolateContext) -> Self {
        self.clone()
    }

    /// Applies `op` to combine `self` (the effect value) onto `underlying`.
    #[must_use]
    fn composite(
        &self,
        underlying: &Self,
        op: CompositeOperation,
        cx: &InterpolateContext,
    ) -> Self {
        match op {
            CompositeOperation::Replace => self.clone(),
            CompositeOperation::Add => self.add(underlying, cx),
            CompositeOperation::Accumulate => self.accumulate(underlying, 1, cx),
        }
    }
}

impl<T: Animatable + Send + Sync> Compose for T {
    fn add(&self, underlying: &Self, _cx: &InterpolateContext) -> Self {
        (*self).__compose_add_scaled(*underlying, 1)
    }

    fn accumulate(&self, underlying: &Self, count: u32, _cx: &InterpolateContext) -> Self {
        (*self).__compose_add_scaled(*underlying, count)
    }
}

/// Premultiplied sRGB colour addition / accumulation (CSS Color 4 / Web
/// Animations 1): adds `count` copies of `underlying` onto `effect`, clamping
/// alpha and each unpremultiplied channel to `0.0..=1.0`.
#[must_use]
pub(crate) fn add_srgb_color(effect: Color, underlying: Color, count: u32) -> Color {
    if count == 0 {
        return effect;
    }
    let ea = f64::from(effect.a);
    let ua = f64::from(underlying.a);
    if !ea.is_finite() || !ua.is_finite() {
        return Color::TRANSPARENT;
    }
    let ea = ea.clamp(0.0, 1.0);
    let ua = ua.clamp(0.0, 1.0);
    let n = f64::from(count);
    let a = (ea + n * ua).clamp(0.0, 1.0);
    if a <= 0.0 {
        return Color::TRANSPARENT;
    }
    let premul = |c: f32, alpha: f64| -> f64 {
        if alpha == 0.0 {
            0.0
        } else {
            let c = f64::from(c);
            if c.is_finite() { c * alpha } else { 0.0 }
        }
    };
    let channel = |e: f32, u: f32| -> f32 {
        let value = (premul(e, ea) + n * premul(u, ua)) / a;
        value.clamp(0.0, 1.0) as f32
    };
    Color {
        r: channel(effect.r, underlying.r),
        g: channel(effect.g, underlying.g),
        b: channel(effect.b, underlying.b),
        a: a as f32,
    }
}

/// Wraps any `Clone + Send + Sync + 'static` value for CSS discrete animation
/// (Web Animations 1 §5.2.1): switches at `t = 0.5` during interpolation and
/// falls back to [`CompositeOperation::Replace`] when composed.
///
/// Useful for animating application enums, labels, visibility flags, or other
/// non-numeric properties inside [`Keyframes`], [`Motion::to`],
/// [`Motion::animate_with`], and [`Anim::compose`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Discrete<T>(pub T);

impl<T> Discrete<T> {
    /// Wraps `value` for discrete animation.
    #[must_use]
    pub const fn new(value: T) -> Self {
        Self(value)
    }

    /// Unwraps the inner value.
    #[must_use]
    pub fn into_inner(self) -> T {
        self.0
    }
}

impl<T> Deref for Discrete<T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<T> DerefMut for Discrete<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl<T> From<T> for Discrete<T> {
    fn from(value: T) -> Self {
        Self(value)
    }
}

impl<T: Clone + 'static> From<Discrete<T>> for Anim<Discrete<T>> {
    fn from(value: Discrete<T>) -> Self {
        Self::constant(value)
    }
}

impl<T: Clone + Send + Sync + 'static> Interpolate for Discrete<T> {
    /// CSS discrete interpolation: returns `self` when `t < 0.5` (or `NaN`),
    /// and `to` from `t = 0.5` onwards.
    fn interpolate(&self, to: &Self, t: f32, _cx: &InterpolateContext) -> Self {
        if t.is_nan() || t < 0.5 {
            self.clone()
        } else {
            to.clone()
        }
    }
}

impl<T: Clone + Send + Sync + 'static> Compose for Discrete<T> {}

impl<T: Clone + PartialEq + Send + Sync + 'static> Target for Discrete<T> {
    type Output = Self;
    type Options = ();

    fn animate(self, motion: &Motion, key: MotionKey, curve: &Curve, (): ()) -> Anim<Self> {
        motion.transition(key, curve, self)
    }
}

impl<T: Clone + PartialEq + Send + Sync + 'static> Playable for Discrete<T> {
    type Output = Self;

    fn play(motion: &Motion, key: MotionKey, curve: &Curve, from: Self, to: Self) -> Anim<Self> {
        motion.play_blend(key, curve, from, to)
    }

    fn enter(motion: &Motion, key: MotionKey, curve: &Curve, from: Self, to: Self) -> Anim<Self> {
        motion.enter_blend(key, curve, from, to)
    }

    fn retire(motion: &Motion, key: MotionKey, curve: &Curve, to: Self) -> Anim<Self> {
        motion.retire_blend(key, curve, to)
    }

    fn get(motion: &Motion, key: MotionKey) -> Option<Anim<Self>> {
        motion.get_blend(key)
    }
}

/// Composition and interpolation options for clock-driven keyframe animations
/// ([`Motion::animate_with`], [`AnimLayer::clock`],
/// [`TransformPose::animate`](crate::transform::TransformPose::animate)).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[non_exhaustive]
pub struct AnimationOptions {
    /// Default composite operation for keyframes that do not specify one.
    pub composite: CompositeOperation,
    /// How values combine across repeated iterations.
    pub iteration_composite: IterationCompositeOperation,
    /// Interpolation context (reference box and colour space).
    pub context: InterpolateContext,
}

impl AnimationOptions {
    /// Creates default animation options (`Replace`, `Replace`,
    /// [`InterpolateContext::DEFAULT`]).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            composite: CompositeOperation::Replace,
            iteration_composite: IterationCompositeOperation::Replace,
            context: InterpolateContext::DEFAULT,
        }
    }

    /// Sets the default [`CompositeOperation`] for keyframes without an
    /// explicit per-keyframe override.
    #[must_use]
    pub const fn with_composite(mut self, composite: CompositeOperation) -> Self {
        self.composite = composite;
        self
    }

    /// Sets the [`IterationCompositeOperation`] across repeated iterations.
    #[must_use]
    pub const fn with_iteration_composite(
        mut self,
        iteration_composite: IterationCompositeOperation,
    ) -> Self {
        self.iteration_composite = iteration_composite;
        self
    }

    /// Sets the [`InterpolateContext`] (reference box and colour space).
    #[must_use]
    pub const fn with_context(mut self, context: InterpolateContext) -> Self {
        self.context = context;
        self
    }
}

/// Shared lock-free state for a clock-driven [`AnimLayer::clock`] layer.
pub(crate) struct ClockLayerState<T> {
    pub(crate) keyframes: Keyframes<T>,
    pub(crate) run: u64,
    pub(crate) options: AnimationOptions,
}

/// Internal representation of one layer in an [`Anim::compose`] or
/// [`TransformPose::compose`](crate::transform::TransformPose::compose) stack.
#[derive(Clone)]
pub(crate) enum LayerKind<T> {
    Clock {
        track: Arc<Track>,
        segment: Arc<ArcSwap<ClockLayerState<T>>>,
        context_override: Option<InterpolateContext>,
    },
    Timeline {
        timeline: Arc<Timeline>,
        keyframes: Keyframes<T>,
        options: TimelineOptions,
    },
    Anim {
        anim: Anim<T>,
        composite: CompositeOperation,
        context: InterpolateContext,
    },
}

/// One layer in a multi-animation composition stack ([`Anim::compose`],
/// [`TransformPose::compose`](crate::transform::TransformPose::compose)).
///
/// Layers are stacked bottom-to-top onto a base value: each active layer
/// composites onto the accumulated value produced by all layers below it,
/// whilst inactive, outside-fill, or cancelled layers are skipped
/// transparently.
#[derive(Clone)]
pub struct AnimLayer<T> {
    pub(crate) kind: LayerKind<T>,
}

impl<T: std::fmt::Debug> std::fmt::Debug for AnimLayer<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.kind {
            LayerKind::Clock { track, .. } => f
                .debug_struct("AnimLayer::Clock")
                .field("track", track)
                .finish_non_exhaustive(),
            LayerKind::Timeline {
                timeline, options, ..
            } => f
                .debug_struct("AnimLayer::Timeline")
                .field("timeline", timeline)
                .field("options", options)
                .finish_non_exhaustive(),
            LayerKind::Anim {
                anim,
                composite,
                context,
            } => f
                .debug_struct("AnimLayer::Anim")
                .field("anim", anim)
                .field("composite", composite)
                .field("context", context)
                .finish(),
        }
    }
}

impl<T> AnimLayer<T> {
    /// Creates a clock-driven keyframe animation layer backed by `motion` at
    /// `key`.
    ///
    /// Idempotent across rebuilds: the underlying track restarts only when
    /// `curve`, `keyframes`, `options.composite`, or
    /// `options.iteration_composite` changes. When the track is outside its
    /// active/fill phase or has been [`Motion::cancel`]led, the layer is
    /// skipped transparently.
    #[must_use]
    pub fn clock(
        motion: &Motion,
        key: MotionKey,
        curve: impl Borrow<Curve>,
        keyframes: Keyframes<T>,
        options: AnimationOptions,
    ) -> Self
    where
        T: Compose + PartialEq,
    {
        motion.clock_layer(key, curve.borrow(), keyframes, options)
    }

    /// Creates a scroll-, view-, or progress-timeline keyframe layer.
    ///
    /// When `timeline` is inactive or outside its active range without a
    /// covering [`Fill`](crate::Fill), the layer is skipped transparently.
    #[must_use]
    pub fn timeline(
        timeline: impl Into<Timeline>,
        keyframes: Keyframes<T>,
        options: TimelineOptions,
    ) -> Self
    where
        T: Compose,
    {
        Self {
            kind: LayerKind::Timeline {
                timeline: Arc::new(timeline.into()),
                keyframes,
                options,
            },
        }
    }

    /// Wraps any existing [`Anim<T>`] handle as a composition layer using
    /// `composite`.
    #[must_use]
    pub fn anim(anim: Anim<T>, composite: CompositeOperation) -> Self
    where
        T: Compose,
    {
        Self {
            kind: LayerKind::Anim {
                anim,
                composite,
                context: InterpolateContext::DEFAULT,
            },
        }
    }

    /// Sets the [`InterpolateContext`] used when evaluating and compositing
    /// this layer.
    #[must_use]
    pub fn with_context(mut self, context: InterpolateContext) -> Self {
        match &mut self.kind {
            LayerKind::Clock {
                context_override, ..
            } => *context_override = Some(context),
            LayerKind::Timeline { options, .. } => options.context = context,
            LayerKind::Anim {
                context: layer_cx, ..
            } => *layer_cx = context,
        }
        self
    }

    /// Extracts the live driver backing this layer, if any.
    pub(crate) fn driver(&self) -> Option<Driver>
    where
        T: Clone + 'static,
    {
        match &self.kind {
            LayerKind::Clock { track, .. } => Some(Driver::Track(Arc::clone(track))),
            LayerKind::Timeline { timeline, .. } => Some(Driver::Timeline(Arc::clone(timeline))),
            LayerKind::Anim { anim, .. } => anim.driver(),
        }
    }
}

/// Snapshots a clock-driven layer's lock-free progress metadata for `reading`,
/// returning `None` when the layer is cancelled or outside its active/fill
/// interval.
pub(crate) fn sample_clock_layer<T>(
    track: &Track,
    segment: &ArcSwap<ClockLayerState<T>>,
    reading: Reading,
) -> Option<(Arc<ClockLayerState<T>>, f32, bool, u64)> {
    if track.is_cancelled() {
        return None;
    }
    let run = track.run();
    let (outside, before, iteration, progress) = match reading {
        Reading::Value => {
            let outside = track.is_outside();
            let before = track.before_flag();
            let iteration = track.iteration();
            let mut p = [0.0];
            track.value_into(&mut p);
            (outside, before, iteration, p[0])
        }
        Reading::Target => {
            let outside = track.is_rest_outside();
            let before = track.rest_before();
            let iteration = track.rest_iteration();
            let mut p = [0.0];
            track.target_into(&mut p);
            (outside, before, iteration, p[0])
        }
    };
    let state = segment.load_full();
    if state.run > run {
        Some((state, 0.0, false, 0))
    } else if outside {
        None
    } else {
        Some((state, progress, before, iteration))
    }
}

impl<T: Compose> Anim<T> {
    /// Composes `layers` bottom-to-top onto `base`, producing a single handle
    /// that folds all active layers on every read.
    ///
    /// * An empty `layers` iterator returns [`Anim::constant`]`(base)`.
    /// * Clock layers that are outside their active/fill phase or cancelled,
    ///   and timeline layers that are inactive or outside their fill phase,
    ///   are skipped transparently.
    /// * [`is_animating`](Self::is_animating), [`is_live`](Self::is_live),
    ///   [`mark_tier`](Self::mark_tier), [`tier`](Self::tier), and
    ///   [`driven_version`](Self::driven_version) all aggregate across every
    ///   layer in the stack.
    #[must_use]
    pub fn compose(base: T, layers: impl IntoIterator<Item = AnimLayer<T>>) -> Self {
        let layers: Box<[AnimLayer<T>]> = layers.into_iter().collect();
        if layers.is_empty() {
            return Self::constant(base);
        }

        let drivers: Vec<Driver> = layers.iter().filter_map(AnimLayer::driver).collect();
        if drivers.is_empty() {
            // Every layer is a constant `Anim` wrapper: fold once up front.
            let folded = fold_layers(&base, &layers, Reading::Value);
            return Self::constant(folded);
        }

        let stack_drivers = StackDrivers::new(drivers);
        Self::stack(stack_drivers, move |reading| {
            fold_layers(&base, &layers, reading)
        })
    }
}

fn fold_layers<T: Compose>(base: &T, layers: &[AnimLayer<T>], reading: Reading) -> T {
    let mut acc = base.clone();
    for layer in layers {
        match &layer.kind {
            LayerKind::Clock {
                track,
                segment,
                context_override,
            } => {
                if let Some((state, progress, before, iteration)) =
                    sample_clock_layer(track, segment, reading)
                {
                    let cx = context_override.unwrap_or(state.options.context);
                    acc = state.keyframes.sample_composed(
                        progress,
                        before,
                        iteration,
                        &acc,
                        state.options.composite,
                        state.options.iteration_composite,
                        &cx,
                    );
                }
            }
            LayerKind::Timeline {
                timeline,
                keyframes,
                options,
            } => {
                if let Some(next) =
                    evaluate_keyframes_composed(timeline.sample(), keyframes, &acc, options)
                {
                    acc = next;
                }
            }
            LayerKind::Anim {
                anim,
                composite,
                context,
            } => {
                let value = match reading {
                    Reading::Value => anim.get(),
                    Reading::Target => anim.target(),
                };
                acc = value.composite(&acc, *composite, context);
            }
        }
    }
    acc
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use iced_core::{
        Color, Degrees, Padding, Pixels, Point, Radians, Rectangle, Size, Vector, border::Radius,
    };

    use super::{
        AnimLayer, AnimationOptions, Compose, CompositeOperation, Discrete,
        IterationCompositeOperation, add_srgb_color,
    };
    use crate::compositing::{BlendMode, ClipPath, Inset, Isolation, MaskLayer, MaskList};
    use crate::decoration::DecorationLine;
    use crate::filter::{DropShadow, Filter, FilterList};
    use crate::geometry::Corners;
    use crate::gradient::{Direction, Gradient, GradientMix, Side};
    use crate::path::DashPattern;
    use crate::shadow::{BoxShadow, BoxShadowList, TextShadow, TextShadowList};
    use crate::testing::FrameClock;
    use crate::transform::{
        Affine, Decomposed, Decomposed3d, Matrix3d, Quaternion, TransformFunction, TransformList,
        TransformOrigin,
    };
    use crate::values::{Length, LengthPercentage, Offset, Position};
    use crate::{
        Anim, Curve, Interpolate, InterpolateContext, Keyframe, Keyframes, Motion, TimingFunction,
        key,
    };

    const CX: InterpolateContext = InterpolateContext::DEFAULT;

    #[test]
    fn animatable_scalars_and_geometry_compose() {
        assert_eq!(3.0_f32.add(&10.0, &CX), 13.0);
        assert_eq!(3.0_f32.accumulate(&10.0, 0, &CX), 3.0);
        assert_eq!(3.0_f32.accumulate(&10.0, 4, &CX), 43.0);
        assert_eq!(
            3.0_f32.composite(&10.0, CompositeOperation::Replace, &CX),
            3.0
        );
        assert_eq!(3.0_f32.composite(&10.0, CompositeOperation::Add, &CX), 13.0);
        assert_eq!(
            3.0_f32.composite(&10.0, CompositeOperation::Accumulate, &CX),
            13.0
        );
        // Saturation past f32::MAX.
        assert_eq!(f32::MAX.accumulate(&f32::MAX, 2, &CX), f32::MAX);
        assert_eq!((-f32::MAX).accumulate(&(-f32::MAX), 2, &CX), -f32::MAX);

        assert_eq!(Pixels(4.0).add(&Pixels(6.0), &CX), Pixels(10.0));
        assert_eq!(
            Vector::new(1.0, 2.0).accumulate(&Vector::new(3.0, 4.0), 2, &CX),
            Vector::new(7.0, 10.0)
        );
        assert_eq!(
            Size::new(10.0, 20.0).add(&Size::new(5.0, 15.0), &CX),
            Size::new(15.0, 35.0)
        );
        assert_eq!(
            Padding {
                top: 1.0,
                right: 2.0,
                bottom: 3.0,
                left: 4.0,
            }
            .add(
                &Padding {
                    top: 10.0,
                    right: 20.0,
                    bottom: 30.0,
                    left: 40.0,
                },
                &CX
            ),
            Padding {
                top: 11.0,
                right: 22.0,
                bottom: 33.0,
                left: 44.0,
            }
        );
        assert_eq!(
            Radius::new(2.0).accumulate(&Radius::new(3.0), 3, &CX),
            Radius::new(11.0)
        );
        assert_eq!(
            Point::new(1.0, -1.0).add(&Point::new(2.0, 5.0), &CX),
            Point::new(3.0, 4.0)
        );
        assert_eq!(
            Rectangle::new(Point::new(1.0, 2.0), Size::new(3.0, 4.0)).add(
                &Rectangle::new(Point::new(10.0, 20.0), Size::new(30.0, 40.0)),
                &CX
            ),
            Rectangle::new(Point::new(11.0, 22.0), Size::new(33.0, 44.0))
        );
        assert_eq!(Radians(1.0).add(&Radians(0.5), &CX), Radians(1.5));
        assert_eq!(
            Length::px(4.0).accumulate(&Length::px(5.0), 3, &CX),
            Length::px(19.0)
        );
        assert_eq!(
            Offset::new(10.0, 0.25).add(&Offset::new(5.0, 0.5), &CX),
            Offset::new(15.0, 0.75)
        );
        assert_eq!(
            Corners::uniform(2.0, 2.0).add(&Corners::uniform(3.0, 3.0), &CX),
            Corners::uniform(5.0, 5.0)
        );
    }

    #[test]
    fn color_premultiplied_srgb_addition_and_accumulation() {
        let red = Color::from_rgb(1.0, 0.0, 0.0);
        let green = Color::from_rgb(0.0, 1.0, 0.0);
        let yellow = Color::from_rgb(1.0, 1.0, 0.0);

        assert_eq!(red.add(&green, &CX), yellow);
        assert_eq!(red.add(&Color::TRANSPARENT, &CX), red);
        assert_eq!(Color::TRANSPARENT.add(&green, &CX), green);
        assert_eq!(
            Color::TRANSPARENT.add(&Color::TRANSPARENT, &CX),
            Color::TRANSPARENT
        );

        let semi_red = Color::from_rgba(1.0, 0.0, 0.0, 0.5);
        let semi_green = Color::from_rgba(0.0, 1.0, 0.0, 0.5);
        assert_eq!(semi_red.add(&Color::TRANSPARENT, &CX), semi_red);
        assert_eq!(Color::TRANSPARENT.add(&semi_red, &CX), semi_red);
        assert_eq!(
            semi_red.add(&semi_green, &CX),
            Color::from_rgba(0.5, 0.5, 0.0, 1.0)
        );
        assert_eq!(semi_red.accumulate(&semi_green, 0, &CX), semi_red);
        assert_eq!(
            add_srgb_color(
                Color::from_rgba(0.2, 0.0, 0.0, 0.25),
                Color::from_rgba(0.0, 0.4, 0.0, 0.25),
                2,
            ),
            Color::from_rgba(
                (0.2 * 0.25 / 0.75) as f32,
                (2.0 * 0.4 * 0.25 / 0.75) as f32,
                0.0,
                0.75,
            )
        );
        // NaN alpha degrades to transparent.
        assert_eq!(
            add_srgb_color(Color::from_rgba(1.0, 0.0, 0.0, f32::NAN), green, 1),
            Color::TRANSPARENT
        );
    }

    #[test]
    fn discrete_wrapper_handles_interpolation_compose_target_and_playable() {
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        enum Mode {
            A,
            B,
        }

        let mut wrapped = Discrete::new(Mode::A);
        assert_eq!(*wrapped, Mode::A);
        *wrapped = Mode::B;
        assert_eq!(wrapped.into_inner(), Mode::B);
        let anim_const: Anim<Discrete<Mode>> = Discrete::from(Mode::A).into();
        assert_eq!(anim_const.get(), Discrete(Mode::A));

        let mode_a = Discrete(Mode::A);
        let mode_b = Discrete(Mode::B);
        assert_eq!(mode_a.interpolate(&mode_b, 0.0, &CX), mode_a);
        assert_eq!(mode_a.interpolate(&mode_b, 0.49, &CX), mode_a);
        assert_eq!(mode_a.interpolate(&mode_b, f32::NAN, &CX), mode_a);
        assert_eq!(mode_a.interpolate(&mode_b, 0.5, &CX), mode_b);
        assert_eq!(mode_a.interpolate(&mode_b, 1.0, &CX), mode_b);

        // Compose falls back to Replace.
        assert_eq!(mode_a.add(&mode_b, &CX), mode_a);
        assert_eq!(mode_a.accumulate(&mode_b, 3, &CX), mode_a);

        // Target & Playable integration.
        let motion = Motion::new();
        let mut clock = FrameClock::new(&motion);
        let curve = Curve::ease(TimingFunction::Linear, Duration::from_millis(100));
        let k1 = key!();
        let _ = motion.to(k1, &curve, mode_a);
        let handle = motion.to(k1, &curve, mode_b);
        assert_eq!(handle.get(), mode_a);
        let _ = clock.run(2); // ~33ms < 50ms
        assert_eq!(handle.get(), mode_a);
        let _ = clock.run(3); // ~83ms >= 50ms
        assert_eq!(handle.get(), mode_b);
        let _ = clock.run_until_settled();
        assert_eq!(handle.get(), mode_b);

        let k2 = key!();
        let played = motion.play(k2, &curve, mode_a, mode_b);
        assert_eq!(motion.get::<Discrete<Mode>>(k2).unwrap().get(), mode_a);
        let _ = clock.run_until_settled();
        assert_eq!(played.get(), mode_b);

        let k3 = key!();
        let entered = motion.enter(k3, &curve, mode_a, mode_b);
        assert_eq!(entered.get(), mode_a);
        let _ = clock.run_until_settled();
        assert_eq!(entered.get(), mode_b);
        let retired = motion.retire(k3, &curve, mode_a);
        let _ = clock.run_until_settled();
        assert_eq!(retired.get(), mode_a);
    }

    #[test]
    fn length_percentage_position_and_origin_compose_and_guard_overflow() {
        let a = LengthPercentage::px(10.0) + LengthPercentage::fraction(0.25);
        let b = LengthPercentage::px(5.0) + LengthPercentage::fraction(0.5);
        assert_eq!(a.add(&b, &CX).resolve(100.0), 90.0);
        assert_eq!(a.accumulate(&b, 0, &CX), a);
        assert_eq!(a.accumulate(&b, 3, &CX).resolve(100.0), 200.0);

        // Large count preserves f64 precision without u32->f32 rounding loss.
        let count = 16_777_217_u32; // 2^24 + 1 (not exact in f32)
        let small = LengthPercentage::px(1.0);
        let acc = LengthPercentage::ZERO.accumulate(&small, count, &CX);
        assert!(acc.is_finite());

        // MAX_CALC_NODES (1024) overflow falls back cleanly to Replace (`self.clone()`).
        // Each 2-arg `min` contributes 3 units, so 200 distinct terms = 600 units
        // each; combining two disjoint 600-unit trees exceeds 1024.
        let big = |offset: f32| {
            let mut expr = LengthPercentage::ZERO;
            for i in 0..200 {
                let term = LengthPercentage::min([
                    LengthPercentage::px(offset + i as f32),
                    LengthPercentage::fraction(0.001 * (i + 1) as f32),
                ]);
                expr = expr + term;
            }
            expr
        };
        let lhs = big(1.0);
        let rhs = big(1000.0);
        assert!(!lhs.has_nan() && !rhs.has_nan());
        let summed = lhs.add(&rhs, &CX);
        assert!(!summed.has_nan(), "overflow must fall back instead of NaN");
        assert_eq!(summed, lhs);

        // Position & TransformOrigin component-wise composition.
        let p1 = Position::new(LengthPercentage::px(10.0), LengthPercentage::fraction(0.2));
        let p2 = Position::new(LengthPercentage::px(5.0), LengthPercentage::fraction(0.3));
        assert_eq!(
            p1.accumulate(&p2, 2, &CX).resolve(Size::new(100.0, 100.0)),
            Point::new(20.0, 80.0)
        );
        let o1 = TransformOrigin::new(LengthPercentage::px(4.0), LengthPercentage::px(6.0)).z(2.0);
        let o2 = TransformOrigin::new(LengthPercentage::px(1.0), LengthPercentage::px(2.0)).z(3.0);
        let oc = o1.accumulate(&o2, 3, &CX);
        assert_eq!(oc.x.resolve(0.0), 7.0);
        assert_eq!(oc.y.resolve(0.0), 12.0);
        assert_eq!(oc.z, Length::px(11.0));
    }

    #[test]
    fn transform_list_add_and_accumulate_cover_2d_3d_and_singular_fallbacks() {
        let box_size = Size::new(200.0, 100.0);
        let cx = CX.with_reference(box_size);

        // Add: list concatenation `[underlying..., self...]`, none is identity.
        let under = TransformList::new().translate_x(10.0);
        let eff = TransformList::new().rotate(Degrees(45.0));
        assert_eq!(
            eff.add(&under, &cx),
            TransformList::new().translate_x(10.0).rotate(Degrees(45.0))
        );
        assert_eq!(eff.add(&TransformList::new(), &cx), eff);
        assert_eq!(TransformList::new().add(&under, &cx), under);

        // Accumulate: 0-count returns self, none + none = none.
        assert_eq!(eff.accumulate(&under, 0, &cx), eff);
        assert_eq!(
            TransformList::new().accumulate(&TransformList::new(), 2, &cx),
            TransformList::new()
        );

        // Translate promotion & percentage preservation.
        let tx = TransformList::new().translate_x(Offset::with_fraction(0.25));
        let ty = TransformList::new().translate_y(20.0);
        assert_eq!(
            tx.accumulate(&ty, 2, &cx),
            TransformList::new().translate(Offset::with_fraction(0.25), 40.0)
        );
        let tz = TransformList::new().translate_z(10.0);
        assert_eq!(
            tx.accumulate(&tz, 3, &cx),
            TransformList::new().translate_3d(Offset::with_fraction(0.25), 0.0, 30.0)
        );

        // 1-based Scale accumulation: e + n*(u - 1).
        let s1 = TransformList::new().scale(1.5, 2.0);
        let s2 = TransformList::new().scale(2.0, 3.0);
        assert_eq!(
            s1.accumulate(&s2, 2, &cx),
            TransformList::new().scale(3.5, 6.0)
        );
        let sz = TransformList::new().scale_z(2.5);
        assert_eq!(
            s1.accumulate(&sz, 2, &cx),
            TransformList::new().scale_3d(1.5, 2.0, 4.0)
        );

        // Rotate and Skew accumulation.
        let r1 = TransformList::new().rotate(Degrees(30.0));
        let r2 = TransformList::new().rotate(Degrees(45.0));
        let r_acc = r1.accumulate(&r2, 2, &cx);
        let TransformFunction::Rotate(angle) = r_acc.functions()[0] else {
            panic!("expected Rotate");
        };
        assert!((angle.0 - 120_f32.to_radians()).abs() < 1e-5);

        let sk1 = TransformList::new().skew_x(Degrees(10.0));
        let sk2 = TransformList::new().skew_x(Degrees(5.0));
        let sk_acc = sk1.accumulate(&sk2, 3, &cx);
        let TransformFunction::SkewX(sk_angle) = sk_acc.functions()[0] else {
            panic!("expected SkewX");
        };
        assert!((sk_angle.0 - 25_f32.to_radians()).abs() < 1e-5);
    }

    #[test]
    fn transform_list_accumulate_handles_2d_3d_matrix_decomposition_and_singular_fallbacks() {
        let box_size = Size::new(200.0, 100.0);
        let cx = CX.with_reference(box_size);

        // Mismatched 2D lists decompose & accumulate in 2D using `cx.reference`.
        let m_eff = TransformList::new()
            .translate_x(Offset::with_fraction(0.5)) // 100px at 200w
            .scale(1.5, 1.0);
        let m_und = TransformList::new().scale(2.0, 1.0).translate_x(10.0); // translation = 20px after scale
        let m_acc = m_eff.accumulate(&m_und, 2, &cx);
        assert!(matches!(m_acc.functions()[0], TransformFunction::Matrix(_)));
        let expected_2d = m_eff
            .to_affine(box_size)
            .unwrap()
            .decompose()
            .accumulate(m_und.to_affine(box_size).unwrap().decompose(), 2)
            .recompose();
        assert_eq!(
            m_acc.to_affine(box_size).unwrap().to_array(),
            expected_2d.to_array()
        );

        // 3D quaternion power & Decomposed3d accumulation.
        let q30 = Matrix3d::with_rotation_y(Degrees(30.0))
            .decompose()
            .unwrap()
            .quaternion;
        assert_eq!(q30.pow(0), Quaternion::IDENTITY);
        let q90_pow = q30.pow(3);
        let q90_ref = Matrix3d::with_rotation_y(Degrees(90.0))
            .decompose()
            .unwrap()
            .quaternion;
        let dot = q90_pow.x * q90_ref.x
            + q90_pow.y * q90_ref.y
            + q90_pow.z * q90_ref.z
            + q90_pow.w * q90_ref.w;
        assert!((dot.abs() - 1.0).abs() < 1e-5, "{q90_pow:?} vs {q90_ref:?}");

        let rx = TransformList::new().rotate_x(Degrees(30.0));
        let ry = TransformList::new().rotate_y(Degrees(45.0));
        let r3d_acc = rx.accumulate(&ry, 2, &cx);
        assert!(matches!(
            r3d_acc.functions()[0],
            TransformFunction::Matrix3d(_)
        ));
        let expected_3d = Decomposed3d::accumulate(
            rx.to_matrix(box_size).decompose().unwrap(),
            ry.to_matrix(box_size).decompose().unwrap(),
            2,
        )
        .recompose();
        for (a, b) in r3d_acc
            .to_matrix(box_size)
            .to_array()
            .iter()
            .zip(expected_3d.to_array())
        {
            assert!((a - b).abs() < 1e-4, "{a} vs {b}");
        }

        // Singular matrix falls back cleanly to Replace (`self.clone()`).
        let singular = TransformList::new().matrix(Affine::with_scale(0.0, 1.0));
        let valid = TransformList::new().matrix(Affine::with_translation(Vector::new(10.0, 0.0)));
        assert_eq!(valid.accumulate(&singular, 1, &cx), valid);
        assert_eq!(singular.accumulate(&valid, 1, &cx), singular);

        // Direct 2D Decomposed::accumulate unit check.
        let d_eff = Affine::with_scale(1.5, 2.0).decompose();
        let d_und = Affine::with_scale(2.0, 1.5).decompose();
        let d_acc = Decomposed::accumulate(d_eff, d_und, 2);
        assert!((d_acc.scale.x - 3.5).abs() < 1e-5);
        assert!((d_acc.scale.y - 3.0).abs() < 1e-5);
    }

    #[test]
    fn filter_list_add_and_accumulate_cover_1_based_0_based_and_mismatch() {
        let a = FilterList::none().blur(2.0).brightness(1.5);
        let b = FilterList::none().blur(3.0).brightness(1.25);

        // Add concatenates [underlying..., self...].
        assert_eq!(
            a.add(&b, &CX),
            FilterList::none()
                .blur(3.0)
                .brightness(1.25)
                .blur(2.0)
                .brightness(1.5)
        );
        assert_eq!(a.add(&FilterList::none(), &CX), a);
        assert_eq!(FilterList::none().add(&b, &CX), b);

        // Accumulate: blur is 0-based (2 + 2*3 = 8), brightness is 1-based (1.5 + 2*(1.25 - 1) = 2.0).
        let acc = a.accumulate(&b, 2, &CX);
        assert_eq!(acc, FilterList::none().blur(8.0).brightness(2.0));

        // Opacity 1-based, clamped to <= 1.0; Grayscale 0-based, clamped to <= 1.0.
        let f1 = FilterList::none().opacity(0.6).grayscale(0.4);
        let f2 = FilterList::none().opacity(0.8).grayscale(0.3);
        let f_acc = f1.accumulate(&f2, 2, &CX);
        // opacity: 0.6 + 2*(0.8 - 1.0) = 0.2; grayscale: 0.4 + 2*0.3 = 1.0
        assert!(matches!(f_acc.filters()[0], Filter::Opacity(v) if (v - 0.2).abs() < 1e-5));
        assert!(matches!(f_acc.filters()[1], Filter::Grayscale(v) if (v - 1.0).abs() < 1e-5));

        // DropShadow accumulates offset, blur, and sRGB colour.
        let ds1 = FilterList::from(Filter::DropShadow(
            DropShadow::new(Vector::new(2.0, 4.0), Color::from_rgb(1.0, 0.0, 0.0))
                .with_blur(Length::px(3.0)),
        ));
        let ds2 = FilterList::from(Filter::DropShadow(
            DropShadow::new(Vector::new(1.0, 2.0), Color::from_rgb(0.0, 1.0, 0.0))
                .with_blur(Length::px(5.0)),
        ));
        let ds_acc = ds1.accumulate(&ds2, 2, &CX);
        let Filter::DropShadow(shadow) = ds_acc.filters()[0] else {
            panic!("expected DropShadow");
        };
        assert_eq!(shadow.offset(), Vector::new(4.0, 8.0));
        assert_eq!(shadow.blur(), Length::px(13.0));
        assert_eq!(shadow.color(), Color::from_rgb(1.0, 1.0, 0.0));

        // Mismatched filter kinds fall back to Replace (`self.clone()`).
        let mismatch = FilterList::none().sepia(0.5);
        assert_eq!(a.accumulate(&mismatch, 1, &CX), a);
    }

    #[test]
    fn box_shadow_and_text_shadow_compose() {
        let outer1 = BoxShadow::new(Vector::new(2.0, 4.0), Color::from_rgb(1.0, 0.0, 0.0))
            .with_blur_radius(6.0)
            .with_spread(1.0);
        let outer2 = BoxShadow::new(Vector::new(1.0, 2.0), Color::from_rgb(0.0, 1.0, 0.0))
            .with_blur_radius(3.0)
            .with_spread(2.0);
        let inset1 = outer1.inset();

        assert_eq!(
            outer1.accumulate(&outer2, 2, &CX),
            BoxShadow::new(Vector::new(4.0, 8.0), Color::from_rgb(1.0, 1.0, 0.0))
                .with_blur_radius(12.0)
                .with_spread(5.0)
        );
        // Mismatched inset falls back to Replace.
        assert_eq!(outer1.accumulate(&inset1, 1, &CX), outer1);

        let list1 = BoxShadowList::from(outer1);
        let list2 = BoxShadowList::from(outer2);
        assert_eq!(list1.add(&list2, &CX), BoxShadowList::new([outer2, outer1]));
        assert_eq!(
            list1.accumulate(&list2, 1, &CX),
            BoxShadowList::from(outer1.add(&outer2, &CX))
        );
        // Mismatched inset at a paired index falls back to self.
        assert_eq!(
            list1.accumulate(&BoxShadowList::from(inset1), 1, &CX),
            list1
        );
        // Shorter list padded with matching inset zero shadow.
        assert_eq!(
            BoxShadowList::none().accumulate(&BoxShadowList::from(inset1), 1, &CX),
            BoxShadowList::from(inset1)
        );

        let ts1 = TextShadow::new(Vector::new(1.0, 2.0), Color::from_rgb(1.0, 0.0, 0.0))
            .with_blur_radius(3.0);
        let ts2 = TextShadow::new(Vector::new(4.0, 5.0), Color::from_rgb(0.0, 0.0, 1.0))
            .with_blur_radius(2.0);
        assert_eq!(
            ts1.accumulate(&ts2, 2, &CX),
            TextShadow::new(Vector::new(9.0, 12.0), Color::from_rgb(1.0, 0.0, 1.0))
                .with_blur_radius(7.0)
        );
        let tlist1 = TextShadowList::from(ts1);
        let tlist2 = TextShadowList::from(ts2);
        assert_eq!(tlist1.add(&tlist2, &CX), TextShadowList::new([ts2, ts1]));
        assert_eq!(
            tlist1.accumulate(&tlist2, 2, &CX),
            TextShadowList::from(ts1.accumulate(&ts2, 2, &CX))
        );
    }

    #[test]
    fn non_additive_types_fall_back_to_replace() {
        assert_eq!(
            BlendMode::Multiply.add(&BlendMode::Screen, &CX),
            BlendMode::Multiply
        );
        assert_eq!(
            Isolation::Isolate.accumulate(&Isolation::Auto, 2, &CX),
            Isolation::Isolate
        );
        let clip_a = ClipPath::inset(Inset::uniform(LengthPercentage::px(4.0)));
        let clip_b = ClipPath::inset(Inset::uniform(LengthPercentage::px(8.0)));
        assert_eq!(clip_a.add(&clip_b, &CX), clip_a);
        let mask_a = MaskLayer::default();
        let mask_b = MaskLayer::default();
        assert_eq!(mask_a.add(&mask_b, &CX), mask_a);
        assert_eq!(
            MaskList::from(mask_a.clone()).accumulate(&MaskList::from(mask_b), 2, &CX),
            MaskList::from(mask_a)
        );
        let grad_a = Gradient::linear(Direction::To(Side::Right))
            .stop(Color::from_rgb(1.0, 0.0, 0.0))
            .stop(Color::from_rgb(0.0, 0.0, 1.0));
        let grad_b = Gradient::linear(Direction::To(Side::Right))
            .stop(Color::from_rgb(0.0, 1.0, 0.0))
            .stop(Color::WHITE);
        assert_eq!(grad_a.add(&grad_b, &CX), grad_a);
        let mix_a = GradientMix::single(grad_a);
        let mix_b = GradientMix::single(grad_b);
        assert_eq!(mix_a.accumulate(&mix_b, 2, &CX), mix_a);
        let dash_a = DashPattern::new([4.0, 2.0]);
        let dash_b = DashPattern::new([8.0, 4.0]);
        assert_eq!(dash_a.add(&dash_b, &CX), dash_a);
        let deco_a = DecorationLine::solid(2.0, Color::BLACK);
        let deco_b = DecorationLine::solid(4.0, Color::WHITE);
        assert_eq!(deco_a.accumulate(&deco_b, 2, &CX), deco_a);
    }

    #[test]
    fn keyframes_partial_and_sample_composed_follow_web_animations() {
        assert!(Keyframes::<f32>::partial([]).is_none());

        // Partial list with omitted 0.0: neutral start = underlying.
        let to_only = Keyframes::partial([Keyframe::new(1.0, 20.0_f32)]).unwrap();
        assert!(to_only.has_implicit_start());
        assert!(!to_only.has_implicit_end());
        assert_eq!(to_only.at(0.0), 20.0, "non-composed sample holds nearest");
        assert_eq!(
            to_only.sample_composed(
                0.0,
                false,
                0,
                &10.0,
                CompositeOperation::Replace,
                IterationCompositeOperation::Replace,
                &CX
            ),
            10.0
        );
        assert_eq!(
            to_only.sample_composed(
                0.5,
                false,
                0,
                &10.0,
                CompositeOperation::Replace,
                IterationCompositeOperation::Replace,
                &CX
            ),
            15.0
        );
        assert_eq!(
            to_only.sample_composed(
                1.0,
                false,
                0,
                &10.0,
                CompositeOperation::Replace,
                IterationCompositeOperation::Replace,
                &CX
            ),
            20.0
        );
    }

    #[test]
    fn keyframes_partial_iteration_accumulate_handles_implicit_endpoints() {
        // Omitted 0% + explicit 100% with Add + IterationAccumulate:
        // iter 0: 5 -> 15; iter 1: 15 -> 25 (continuous, no double-counting!).
        let delta_to = Keyframes::partial([Keyframe::new(1.0, 10.0_f32)]).unwrap();
        assert_eq!(
            delta_to.sample_composed(
                0.0,
                false,
                0,
                &5.0,
                CompositeOperation::Add,
                IterationCompositeOperation::Accumulate,
                &CX
            ),
            5.0
        );
        assert_eq!(
            delta_to.sample_composed(
                1.0,
                false,
                0,
                &5.0,
                CompositeOperation::Add,
                IterationCompositeOperation::Accumulate,
                &CX
            ),
            15.0
        );
        assert_eq!(
            delta_to.sample_composed(
                0.0,
                false,
                1,
                &5.0,
                CompositeOperation::Add,
                IterationCompositeOperation::Accumulate,
                &CX
            ),
            15.0
        );
        assert_eq!(
            delta_to.sample_composed(
                1.0,
                false,
                1,
                &5.0,
                CompositeOperation::Add,
                IterationCompositeOperation::Accumulate,
                &CX
            ),
            25.0
        );

        // Omitted 100% with Replace + IterationAccumulate:
        // iter 0: 0 -> 10 (underlying); iter 1: 10 -> 20.
        let from_only = Keyframes::partial([Keyframe::new(0.0, 0.0_f32)]).unwrap();
        assert!(!from_only.has_implicit_start());
        assert!(from_only.has_implicit_end());
        assert_eq!(
            from_only.sample_composed(
                0.0,
                false,
                1,
                &10.0,
                CompositeOperation::Replace,
                IterationCompositeOperation::Accumulate,
                &CX
            ),
            10.0
        );
        assert_eq!(
            from_only.sample_composed(
                1.0,
                false,
                1,
                &10.0,
                CompositeOperation::Replace,
                IterationCompositeOperation::Accumulate,
                &CX
            ),
            20.0
        );
    }

    #[test]
    fn keyframes_sample_composed_supports_per_keyframe_override_and_transform_accumulation() {
        // Per-keyframe composite override.
        let mixed = Keyframes::new([
            Keyframe::new(0.0, 2.0_f32).with_composite(CompositeOperation::Add),
            Keyframe::new(1.0, 50.0).with_composite(CompositeOperation::Replace),
        ]);
        assert_eq!(mixed.frames()[0].composite(), Some(CompositeOperation::Add));
        assert_eq!(
            mixed.sample_composed(
                0.0,
                false,
                0,
                &10.0,
                CompositeOperation::Replace,
                IterationCompositeOperation::Replace,
                &CX
            ),
            12.0
        );
        assert_eq!(
            mixed.sample_composed(
                0.5,
                false,
                0,
                &10.0,
                CompositeOperation::Replace,
                IterationCompositeOperation::Replace,
                &CX
            ),
            31.0
        );

        // TransformList Add + IterationAccumulate does not double-count `underlying`.
        let slide = Keyframes::between(
            TransformList::new().translate_x(0.0),
            TransformList::new().translate_x(10.0),
        );
        let underlying_rot = TransformList::new().rotate(Degrees(45.0));
        assert_eq!(
            slide.sample_composed(
                1.0,
                false,
                1,
                &underlying_rot,
                CompositeOperation::Add,
                IterationCompositeOperation::Accumulate,
                &CX
            ),
            TransformList::new().rotate(Degrees(45.0)).translate_x(20.0)
        );
    }

    #[test]
    fn anim_compose_empty_and_constant_fast_paths_and_compact_size() {
        let empty = Anim::compose(42.0_f32, std::iter::empty());
        assert_eq!(empty.get(), 42.0);
        assert!(!empty.is_live());
        assert!(!empty.is_animating());
        assert_eq!(empty.driven_version(), None);

        let const_only = Anim::compose(
            10.0_f32,
            [
                AnimLayer::anim(Anim::constant(5.0), CompositeOperation::Add),
                AnimLayer::anim(Anim::constant(2.0), CompositeOperation::Accumulate),
            ],
        );
        assert_eq!(const_only.get(), 17.0);
        assert!(!const_only.is_live());
        assert_eq!(const_only.driven_version(), None);

        // `Inner::Stack` stores only `(Arc<StackDrivers>, GroupProject<T>)`,
        // keeping `Anim<f32>` compact.
        assert!(
            std::mem::size_of::<Anim<f32>>() <= 48,
            "Anim<f32> size grew unexpectedly: {}",
            std::mem::size_of::<Anim<f32>>()
        );

        // Builder smoke check for AnimationOptions.
        let opts = AnimationOptions::new()
            .with_composite(CompositeOperation::Add)
            .with_iteration_composite(IterationCompositeOperation::Accumulate)
            .with_context(CX.with_reference(Size::new(10.0, 20.0)));
        assert_eq!(opts.composite, CompositeOperation::Add);
        assert_eq!(
            opts.iteration_composite,
            IterationCompositeOperation::Accumulate
        );
        assert_eq!(opts.context.reference, Some(Size::new(10.0, 20.0)));
    }

    #[test]
    fn r1_sample_composed_iteration_accumulate_mixed_composite() {
        // Part 1: `!implicit_end` with `kf[0] = Replace` and `kf[1] = Add`:
        // iter 0: 0 -> 15; iter 1: 15 -> 20; iter 2: 20 -> 25 (continuous!).
        let mixed_add = Keyframes::new([
            Keyframe::new(0.0, 0.0_f32).with_composite(CompositeOperation::Replace),
            Keyframe::new(1.0, 5.0).with_composite(CompositeOperation::Add),
        ]);
        let sample_add = |p, iter| {
            mixed_add.sample_composed(
                p,
                false,
                iter,
                &10.0,
                CompositeOperation::Replace,
                IterationCompositeOperation::Accumulate,
                &CX,
            )
        };
        assert_eq!(sample_add(0.0, 0), 0.0);
        assert_eq!(sample_add(1.0, 0), 15.0);
        assert_eq!(
            sample_add(0.0, 1),
            15.0,
            "iter 1 start must continue from end of iter 0"
        );
        assert_eq!(sample_add(1.0, 1), 20.0);
        assert_eq!(
            sample_add(0.0, 2),
            20.0,
            "iter 2 start must continue from end of iter 1"
        );
        assert_eq!(sample_add(1.0, 2), 25.0);

        // Same with `kf[1] = Accumulate`.
        let mixed_acc = Keyframes::new([
            Keyframe::new(0.0, 0.0_f32).with_composite(CompositeOperation::Replace),
            Keyframe::new(1.0, 5.0).with_composite(CompositeOperation::Accumulate),
        ]);
        let sample_acc = |p, iter| {
            mixed_acc.sample_composed(
                p,
                false,
                iter,
                &10.0,
                CompositeOperation::Replace,
                IterationCompositeOperation::Accumulate,
                &CX,
            )
        };
        assert_eq!(sample_acc(0.0, 1), 15.0);
        assert_eq!(sample_acc(0.0, 2), 20.0);

        // `op != Replace && end_op == Replace`: end does not include underlying, so iter 1 adds 50.
        let add_then_replace = Keyframes::new([
            Keyframe::new(0.0, 2.0_f32).with_composite(CompositeOperation::Add),
            Keyframe::new(1.0, 50.0).with_composite(CompositeOperation::Replace),
        ]);
        let sample_ar = |p, iter| {
            add_then_replace.sample_composed(
                p,
                false,
                iter,
                &10.0,
                CompositeOperation::Replace,
                IterationCompositeOperation::Accumulate,
                &CX,
            )
        };
        assert_eq!(sample_ar(0.0, 1), 62.0);
        assert_eq!(sample_ar(1.0, 1), 100.0);
    }

    #[test]
    fn r1_sample_composed_iteration_accumulate_implicit_end() {
        // `implicit_end` with animation-level `Add` and authored `0%` `Replace`:
        // implicit 100% is zero-delta neutral over `underlying`, so neither authored nor
        // neutral frames accumulate `underlying`.
        let implicit_end_add = Keyframes::partial([
            Keyframe::new(0.0, 5.0_f32).with_composite(CompositeOperation::Replace)
        ])
        .unwrap();
        let sample_imp_add = |p, iter| {
            implicit_end_add.sample_composed(
                p,
                false,
                iter,
                &10.0,
                CompositeOperation::Add,
                IterationCompositeOperation::Accumulate,
                &CX,
            )
        };
        assert_eq!(sample_imp_add(0.0, 0), 5.0);
        assert_eq!(sample_imp_add(1.0, 0), 10.0);
        assert_eq!(
            sample_imp_add(0.0, 1),
            5.0,
            "implicit neutral 100% under Add must not accumulate underlying onto authored Replace frame"
        );
        assert_eq!(sample_imp_add(1.0, 1), 10.0);

        // Dual case: `implicit_end` with animation-level `Replace` and authored `0%` `Add`:
        // implicit 100% is Replace(underlying), so both authored and neutral frames accumulate
        // `underlying` consistently each iteration.
        let implicit_end_replace = Keyframes::partial([
            Keyframe::new(0.0, 5.0_f32).with_composite(CompositeOperation::Add)
        ])
        .unwrap();
        let sample_imp_rep = |p, iter| {
            implicit_end_replace.sample_composed(
                p,
                false,
                iter,
                &10.0,
                CompositeOperation::Replace,
                IterationCompositeOperation::Accumulate,
                &CX,
            )
        };
        assert_eq!(sample_imp_rep(0.0, 0), 15.0);
        assert_eq!(sample_imp_rep(1.0, 0), 10.0);
        assert_eq!(sample_imp_rep(0.0, 1), 25.0);
        assert_eq!(sample_imp_rep(1.0, 1), 20.0);

        // Both implicit start and implicit end: neutral 0% and 100% stay consistent.
        let mid_only = Keyframes::partial([Keyframe::new(0.5, 5.0_f32)]).unwrap();
        let sample_mid = |p, op| {
            mid_only.sample_composed(
                p,
                false,
                1,
                &10.0,
                op,
                IterationCompositeOperation::Accumulate,
                &CX,
            )
        };
        assert_eq!(sample_mid(0.0, CompositeOperation::Replace), 20.0);
        assert_eq!(sample_mid(0.5, CompositeOperation::Replace), 15.0);
        assert_eq!(sample_mid(0.0, CompositeOperation::Add), 10.0);
        assert_eq!(sample_mid(0.5, CompositeOperation::Add), 15.0);
    }

    #[test]
    fn r8_add_srgb_color_clamps_alphas_and_rejects_non_finite() {
        let mid = Color {
            r: 0.5,
            g: 0.25,
            b: 0.75,
            a: 1.0,
        };

        // Non-finite alphas must return TRANSPARENT (not clamp +inf to 1.0).
        for bad_alpha in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            let bad = Color {
                r: 1.0,
                g: 0.0,
                b: 0.0,
                a: bad_alpha,
            };
            assert_eq!(add_srgb_color(bad, mid, 1), Color::TRANSPARENT);
            assert_eq!(add_srgb_color(mid, bad, 1), Color::TRANSPARENT);
        }

        // Negative alpha on effect clamps to 0.0 before premultiplying, so underlying survives.
        let neg_alpha = Color {
            r: 1.0,
            g: 0.0,
            b: 0.0,
            a: -0.5,
        };
        let half = Color {
            r: 0.0,
            g: 1.0,
            b: 0.0,
            a: 0.5,
        };
        assert_eq!(add_srgb_color(neg_alpha, half, 1), half);

        // Alpha > 1.0 clamps to 1.0 before premultiplying.
        let over_alpha = Color {
            r: 0.2,
            g: 0.0,
            b: 0.0,
            a: 2.0,
        };
        let added = add_srgb_color(over_alpha, half, 1);
        assert!((added.r - 0.2).abs() < 1e-6, "{added:?}");
        assert!((added.g - 0.5).abs() < 1e-6, "{added:?}");
        assert!((added.a - 1.0).abs() < 1e-6, "{added:?}");

        // Zero-alpha colour with NaN/Inf RGB must not poison underlying channels (`0.0 * NaN`).
        let nan_rgb_transparent = Color {
            r: f32::NAN,
            g: f32::INFINITY,
            b: f32::NEG_INFINITY,
            a: 0.0,
        };
        assert_eq!(add_srgb_color(nan_rgb_transparent, mid, 1), mid);
    }
}
