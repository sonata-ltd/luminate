# Animation Composition and Stacking

CSS Animations Level 2 (`animation-composition`) and Web Animations Level 1
(`composite`, `iterationComposite`, partial/neutral keyframes, multi-animation
stacking, discrete animation, and chronological animation event ordering) in
`iced_animate`, re-exported from `iced_texture_cache` and
`iced_luminate::widget::compositing`.

## Architecture

- **`animate/src/compose.rs`:** `CompositeOperation`,
  `IterationCompositeOperation`, `Compose`, `add_srgb_color`, `Discrete<T>`,
  `AnimationOptions`, `AnimLayer<T>`, and `Anim::compose`.
- **`animate/src/keyframes.rs`:** per-keyframe `Keyframe::with_composite`,
  `Keyframes::partial` (implicit neutral `0.0`/`1.0` endpoints), and
  `Keyframes::sample_composed`.
- **`animate/src/engine.rs` & `animate/src/track.rs`:** `Motion::animate_with`
  (idempotent composed clock keyframes with in-place `base` and `context`
  updates), `AnimLayer::clock`, `Track::is_cancelled`, exact CSS active
  `elapsedTime`, and chronological sorting of `MotionEvent`s inside
  `Motion::tick`.
- **`animate/src/timeline/mod.rs` & `animate/src/value.rs`:**
  `TimelineOptions::{with_composite, with_iteration_composite}`,
  `evaluate_keyframes_composed`, `Timeline::evaluate_composed`,
  `Anim::from_timeline_composed`, and `StackDrivers` (aggregating
  `is_animating`, `is_live`, `mark_tier`, `tier`, and `driven_version` across
  every layer in an `Anim::compose` stack).
- **`animate/src/transform/pose.rs`:** deferred `TransformPose::animate`,
  `TransformPose::compose`, and `TransformPose::from_timeline_with`, capturing
  lock-free snapshots on `Anim::get`/`Anim::target` and resolving percentages
  and matrix decompositions only once `Layer` supplies its laid-out
  `bounds.size()`.

## Semantics baseline

Drafts pinned against the W3C CSS and Web Animations specifications:

| Spec | Used for |
|---|---|
| Web Animations Level 1 §5.2.1 | `Discrete<T>`: discrete interpolation switching at `t = 0.5` (`NaN` stays on `self`) and `Replace` fallback under composition |
| Web Animations Level 1 §5.2.3 & CSS Animations Level 2 | `CompositeOperation::{Replace, Add, Accumulate}`, per-keyframe overrides (`Keyframe::with_composite`), and bottom-to-top stacking (`Anim::compose`, `TransformPose::compose`) |
| Web Animations Level 1 §5.3.1–§5.3.2 | `IterationCompositeOperation::{Replace, Accumulate}`, `Keyframes::partial` virtual neutral `0.0`/`1.0` endpoints resolving to the underlying value, and `Keyframes::sample_composed` |
| CSS Transforms Level 2 §15 | `TransformList` `Add` (`[underlying..., self...]`) and `Accumulate` (matching function accumulation with 1-based scale and `%`-preserving translate promotion; 2D/3D matrix decomposition fallback) |
| CSS Filter Effects Level 1 §8 | `FilterList` `Add` (`[underlying..., self...]`) and `Accumulate` (prefix matching with identity padding; 1-based vs 0-based numeric rules; `DropShadow` accumulation) |
| CSS Backgrounds 3 / CSS Text Decoration 3 & WPT `shadow-composition` | `BoxShadowList` / `TextShadowList` `Add` (`[underlying..., self...]`) and `Accumulate` (padding shorter lists with matching-`inset` zero shadows; mismatched `inset` falling back to `Replace`) |
| CSS Animations Level 1 §4.2 & CSS Transitions Level 1 §6 | Chronological `MotionEvent` ordering and exact active `elapsedTime` for `Start`, `Iteration`, `End`, and `Cancel` |

## `Compose` semantics by value type

Every `Compose` implementation provides:

- `add(&self, underlying, cx) -> Self` (`CompositeOperation::Add`),
- `accumulate(&self, underlying, count, cx) -> Self`
  (`CompositeOperation::Accumulate` with `count = 1`, and
  `IterationCompositeOperation::Accumulate` with `count = iteration`), returning
  `self.clone()` when `count == 0`,
- `composite(&self, underlying, op, cx) -> Self`.

| Type | `Add` | `Accumulate` (`count = n`) |
|---|---|---|
| Scalars & geometry (`Animatable`: `f32`, `Pixels`, `Vector`, `Size`, `Point`, `Rectangle`, `Padding`, `Radius`, `Radians`, `Length`, `Offset`, `Corners`, `Wave`) | Component-wise `self + underlying` (saturated in `f64`). | Component-wise `self + n * underlying` (saturated in `f64`). |
| `Color` | Premultiplied sRGB addition (`add_srgb_color`, `n = 1`): `a = clamp(ea + ua, 0, 1)`, `c = clamp((e·ea + u·ua) / a, 0, 1)`. Zero or non-finite alpha yields `Color::TRANSPARENT`. | Same formula with `n * ua` and `n * u·ua`. |
| `LengthPercentage` | Symbolic `calc(self + underlying)` preserving `%` and `px` terms. Falls back cleanly to `Replace` (`self.clone()`) if combining trees would exceed `MAX_CALC_NODES` (`1024`). | Symbolic `calc(self + n * underlying)` using `f64` precision for `n`; same `MAX_CALC_NODES` fallback. |
| `Position` | Component-wise `LengthPercentage` on `x` and `y`. | Component-wise `LengthPercentage::accumulate` on `x` and `y`. |
| `TransformOrigin` | Component-wise `LengthPercentage` on `x`/`y` and `Length` on `z`. | Component-wise accumulation on `x`, `y`, and `z`. |
| `TransformList` | List concatenation `[underlying..., self...]`; empty list (`none`) is the identity. | Pads shorter list with matching identities; accumulates matching primitives component by component (translate promotion preserving `%`, 1-based scale `e + n·(u − 1)`, additive rotate/skew); mismatched tails collapse via 2D (`Decomposed::accumulate`) or 3D (`Decomposed3d::accumulate` with `Quaternion::pow`) matrix decomposition against `cx.reference`. Singular matrices or overflow fall back to `Replace`. |
| `FilterList` | List concatenation `[underlying..., self...]`; `none` is the identity. | When one list's kinds are a prefix of the other's, pads the shorter with identities and accumulates pair by pair: 1-based (`e + n·(u − 1)`) for `Brightness`, `Contrast`, `Opacity`, `Saturate`; 0-based (`e + n·u`) for `Blur`, `Grayscale`, `Invert`, `Sepia`, `HueRotate`; component-wise + premultiplied sRGB colour for `DropShadow`; clamped to CSS used-value ranges. Mismatched lists fall back to `Replace`. |
| `BoxShadow` / `BoxShadowList`, `TextShadow` / `TextShadowList` | Lists concatenate `[underlying..., self...]` (`none` is identity); single shadows delegate to `accumulate(..., 1)`. | Lists pad the shorter with transparent zero shadows matching the paired entry's `inset` flag and accumulate offset, blur radius (clamped `>= 0`), spread, and premultiplied sRGB colour. Any paired `inset` mismatch falls back to `Replace`. |
| Non-additive types (`BlendMode`, `Isolation`, `ClipPath`, `MaskLayer`, `MaskList`, `Gradient`, `GradientMix`, `DashPattern`, `DecorationLine`, `Discrete<T>`) | Default `Replace` fallback (`self.clone()`). | Default `Replace` fallback (`self.clone()`). |

## Partial keyframes and `sample_composed`

`Keyframes::new` clamps and sorts frames, duplicating the first/last authored
value when `0.0` or `1.0` is missing (for non-composed playback).
`Keyframes::partial` preserves omitted endpoints as flags (`implicit_start`,
`implicit_end`), returning `None` for an empty input.

When `Keyframes::sample_composed` evaluates a list at `(progress, before,
iteration, underlying, composite, iteration_composite, cx)`:

1. Virtual endpoints at `0.0` / `1.0` act as Web Animations neutral keyframes
   whose un-accumulated value is `underlying`.
2. Each authored keyframe selects `kf.composite.unwrap_or(composite)`.
3. Under `IterationCompositeOperation::Accumulate` with `iter_count > 0`
   (`eval_virtual_frame`):
   - When `1.0` is explicit (`!implicit_end`), let `end_kf` be the final
     authored keyframe and `end_op = end_kf.composite.unwrap_or(composite)`:
     - An authored keyframe whose resolved `op` matches `end_op` (or with
       `op != Replace && end_op == Replace`) accumulates `iter_count` raw
       copies of `end_kf.value` before compositing onto `underlying` with `op`.
     - An authored keyframe with `op == Replace` and `end_op != Replace`
       accumulates one copy of the iteration-0 composited end
       (`end_kf.value.composite(underlying, end_op, cx)`) followed by
       `iter_count − 1` raw copies of `end_kf.value`, keeping every iteration
       boundary continuous.
     - A virtual neutral `0.0` keyframe (`implicit_start && !implicit_end`)
       accumulates `iter_count` copies of `end_kf.value` onto `underlying` when
       `end_op == Replace`, or composites
       `end_kf.value.accumulate(&end_kf.value, iter_count − 1, cx)` onto
       `underlying` with `end_op` when `end_op != Replace`.
   - When `1.0` is implicit (`implicit_end`), both authored and neutral
     keyframes branch consistently on the animation-level `composite`: under
     `CompositeOperation::Replace`, both accumulate `iter_count` copies of
     `underlying` (authored frames then composite onto `underlying` with their
     resolved `op`); under `Add`/`Accumulate`, the implicit `1.0` endpoint
     carries zero delta, so neither authored nor neutral frames accumulate
     `underlying`.
4. Eased interval interpolation runs between the two resolved virtual endpoints
   (a neutral start eases linearly; an authored keyframe uses its own
   `TimingFunction`).

## Clock animations, timelines, and stacking

- **`AnimationOptions`:** carries `composite`, `iteration_composite`, and
  `context` (`InterpolateContext`), defaulting to `(Replace, Replace, DEFAULT)`.
- **`Motion::animate_with(key, curve, keyframes, base, options)`:** plays a
  composed clock-driven keyframe animation against `base`. Rebuilds are
  idempotent: the track restarts only when `curve`, `keyframes`,
  `options.composite`, or `options.iteration_composite` changes. Changing `base`
  or `options.context` updates the `ArcSwap<ComposedKeyframeRun<T>>` in place
  without restarting the track, unconditionally calling `track.mark_dirty()`
  (marking it dirty and waking it) so layout or paint refreshes on the next
  frame even if the track is paused or settled. (Updating `options.context` on
  an idempotent `AnimLayer::clock` rebuild likewise updates
  `ArcSwap<ClockLayerState<T>>` in place and unconditionally marks and wakes
  the track.)
- **Timelines:** `TimelineOptions::{with_composite, with_iteration_composite}`
  configures composition on `Timeline::evaluate_composed`,
  `Anim::from_timeline_composed`, `TransformPose::from_timeline_with`, and
  `AnimLayer::timeline`.
- **Multi-animation stacks (`AnimLayer` & `Anim::compose`):**
  - `AnimLayer::clock(&motion, key, curve, keyframes, options)` — clock-driven
    keyframe layer.
  - `AnimLayer::timeline(timeline, keyframes, options)` — scroll-, view-, or
    progress-timeline layer.
  - `AnimLayer::anim(anim, composite)` — wraps any existing `Anim<T>` handle.
  - `AnimLayer::with_context(cx)` — overrides `InterpolateContext` for a layer.
  - `Anim::compose(base, layers)` folds active layers bottom-to-top onto `base`
    on every read. Layers that are outside their active/fill interval (for
    instance `Fill::None` after completion), inactive (unregistered or
    non-scrollable timeline), or `Motion::cancel`led — whether cancelled
    mid-flight or after settling under a forwards fill (`Fill::Forwards` /
    `Fill::Both`) — are **skipped transparently**, dropping their effect back
    to `base` and leaving the accumulated value from layers beneath intact
    (with `Motion::cancel` returning `true`, emitting `EventKind::Cancel`, and
    marking and waking the track).
  - `StackDrivers` aggregates `touch`, `is_animating`, `is_live`, `mark_tier`,
    `tier` (highest tier across all layers), and `driven_version` (order-sensitive
    mix of all external `Progress` and `Timeline` layer versions), so mixed
    scroll + clock stacks drive `Layer` at `Tier::Composite` with zero
    `own_cache` re-records and settle cleanly to `RedrawRequest::Wait` once
    clocks finish and scroll is stationary.

## Deferred `TransformPose` composition

Because `TransformList` percentages (`Offset::with_fraction`) and mismatched
matrix decompositions depend on the widget's laid-out box size:

- `TransformPose::animate(&motion, key, curve, keyframes, base, options)`
  snapshots `(progress, before, iteration)` lock-free on `get()`/`target()` and
  calls `sample_composed` inside `TransformPose::resolve(bounds.size())`,
  filling `options.context.reference` with `bounds.size()` when unset.
- `TransformPose::compose(base, layers)` snapshots every `AnimLayer<TransformList>`
  lock-free on `get()`/`target()` into `LayerSnapshot`s and folds the stack
  bottom-to-top inside `TransformPose::resolve(bounds.size())`, injecting
  `bounds.size()` into any layer whose `InterpolateContext::reference` is
  `None`.
- `Layer::transform` binds the composed `TransformPose` handle at
  `Tier::Composite`, so rendered pixels, pointer hit-testing (inverse transform
  mapping), and `own_cache` reuse all follow the exact composed transform
  without layout invalidation or texture re-recording.

## `Discrete<T>`

`Discrete<T>` wraps any `Clone + Send + Sync + 'static` value for CSS discrete
animation (Web Animations Level 1 §5.2.1):

- `Interpolate`: returns `self` while `t < 0.5` (or `t.is_nan()`), and `to`
  from `t >= 0.5`.
- `Compose`: inherits the default `Replace` fallback.
- `Target` and `Playable` (when `T: PartialEq`): works directly with
  `Motion::{to, play, enter, retire, get}`, `Keyframes`, `Motion::animate_with`,
  and `Anim::compose`.

## Chronological event ordering and exact CSS `elapsedTime`

During `Motion::tick(now)`, each advancing track computes exact event
timestamps in `f64` engine seconds along with exact CSS active `elapsedTime`
(excluding positive delay):

- **`Start`:** fires at `begin + delay.max(0.0)` with
  `elapsed = (-delay).clamp(0.0, active_duration)` (so a negative delay reports
  the CSS spec's skipped active duration rather than zero or frame jitter).
- **`Iteration`:** when one tick spans one or more iteration boundaries, emits
  one `EventKind::Iteration` per crossed boundary `k` at
  `begin + delay + k * period` with `elapsed = k * period`, capped at 16
  `Iteration` events per track per tick (`iters.count.min(16)`) so a long stall
  cannot flood the bounded event queue.
- **`End`:** for eased curves, fires at `begin + delay + active_duration` with
  `elapsed = active_duration` (independent of frame overshoot); for springs,
  fires at `now` with `(local - delay).max(0.0)`.
- **`Cancel`:** records `active_elapsed(now)` immediately when cancelled or
  interrupted (including cancelling a settled forwards-filling
  `AnimLayer::clock` layer back to its underlying `base`).

Before appending to the bounded `events` ring buffer (`MAX_EVENTS = 1024`),
`Motion::tick` sorts all events fired during the tick by
`(engine_time, track_order, phase_rank)` — chronological time first, then
monotonic track creation order for ties, then phase order (`Start < Iteration <
End`). `Motion::drain_events()` returns events in this exact deterministic
order.
