# Animation

`iced_animate`'s engine: keyed tracks outside the widget tree, resolved inside
widgets, on one clock. CSS transitions and animations (items 8 and 9 of the
CSS feature list) build on the pieces below.

## One clock

`Motion::tick(now)` (called once per frame by `Host`) charges the real time
since the previous frame, at any frame rate and however long the gap: after
a stall (an occluded window, a pipeline compiling) an animation is where real
time puts it, as on a CSS document timeline. Values are a pure function of
the clock: the same instants give the same values at any frame rate. While
nothing moves the clock stands still, and a run declared after an idle
stretch starts at the instant it is declared; the first frame after a
declaration already moves. Tests drive the clock synthetically
(`testing::declare_at`, behind the `testing` feature).

## Interpolate

`iced_animate::Interpolate` is the one pure blend every animatable value
implements: `interpolate(&self, to, t, &InterpolateContext) -> Self`, with no
engine, clock or state behind it. `InterpolateContext` carries the reference
box (for percentages that cannot stay symbolic; `None` treats them as zero)
and the colour interpolation (`ColorAnimation`). Every `Animatable` has it
through a blanket impl; `LengthPercentage`, `TransformList`,
`TransformOrigin`, `FilterList`, `Gradient` and `GradientMix` implement it
per their CSS specs. A pair that cannot interpolate switches at `t = 0.5`.

Transitions, keyframes and externally driven progress all evaluate it:

- `Motion::to` / `to_with` / `to_set`: a transition to a target, idempotent
  per rebuild. Structured values (`LengthPercentage`, `Gradient`,
  `FilterList`, `TransformOrigin`) animate number by number, each number its
  own spring or ease keeping its velocity across a retarget. A
  `LengthPercentage` with `min()`/`max()`/`clamp()` animates as CSS Values 4
  §10.14 says: `calc((1 − p)·A + p·B)`, each end's comparison evaluated whole
  at the current reference size.
- `Motion::transition(key, curve, value)`: a custom `Interpolate` value
  through a 0→1 progress; a retarget starts from the current pose.
- `Motion::animate(key, curve, Keyframes<T>)` and
  `Motion::animate_with(key, curve, Keyframes<T>, base, AnimationOptions)`:
  CSS `@keyframes` (`Keyframe<T>`, per-keyframe timing functions and
  `CompositeOperation` overrides, `Keyframes::partial` neutral endpoints, and
  `IterationCompositeOperation`).
- `AnimLayer` / `Anim::compose` and deferred `TransformPose::animate` /
  `TransformPose::compose`: multi-animation bottom-to-top stacking combining
  clock tracks, scroll/view timelines, and existing `Anim<T>` handles (with
  transparent skipping of outside-fill, inactive, and cancelled layers), plus
  `Discrete<T>` for discrete CSS interpolation. See
  `docs/design/composition.md`.
- `Anim::driven(&progress, f)` and `Anim::from_timeline` /
  `Anim::from_timeline_with` / `Anim::from_timeline_composed` /
  `Anim::on_timeline` (plus `TransformPose::from_timeline` /
  `from_timeline_with` for `%`-bearing transform lists): values driven
  by an external `Progress`, `ScrollTimeline`, or `ViewTimeline` (CSS
  Scroll-Driven Animations Level 1), not by the clock. Widgets observe changes
  in O(1) via `Anim::driven_version()` and stay completely idle when
  stationary; `Motion::timelines()` exposes a `TimelineRegistry` wired into
  `Motion::tick` for zero-spin `Tier::Layout` invalidation. See
  `docs/design/scroll-timeline.md`.

## Timing

- `Curve::spring(SpringParams::new(bounce, duration))`: a closed-form spring
  whose duration is perceptual (calibrated as SwiftUI's). Springs keep
  velocity across retargets and ignore repeat and direction (a warning is
  logged once): use keyframes for a repeating motion.
- `Curve::ease(TimingFunction, duration)`: CSS Easing Functions 1 and 2, the
  one easing vocabulary (keywords, `cubic-bezier`, `steps` with every jump
  position, `linear()` with its fix-ups via `TimingFunction::linear`).
  `Curve::INSTANT` is a zero-length ease.
- `Delay` is signed: `Delay::after(d)` waits, `Delay::before(d)` starts part
  way in (`Curve::with_delay`, `Curve::delayed`).
- `Fill::{None, Forwards, Backwards, Both}` (`Curve::fill`).
- `Repeat::times(n)`, `Repeat::iterations(f32)` (fractional counts),
  `Repeat::forever()`, directions (`reverse`, `alternate`,
  `alternate_reverse`), and `gap` (a pause between runs, a non-CSS
  extension).
- CSS transition reversal shortening: reversing to where a transition
  started shortens the reverse run by how far the first one got (CSS
  Transitions §3).

## Control and events

`Motion::{set, cancel, pause, resume, seek, play_state, is_animating}` give
instant set, cancel, pause and resume keeping the position, and seek.
`Motion::drain_events()` returns the `MotionEvent`s since the last drain,
sorted chronologically by exact event time (with monotonic track-order and
phase tie-breaking) and exact CSS active `elapsedTime`
(`EventKind::{Run, Start, Iteration, End, Cancel}`). See
`docs/design/composition.md`.

## Tiers

Every track has a `Tier` set by the widget that binds it: `Composite`
(redraw without recording cached textures again), `Paint` (redraw), `Layout`
(relayout and redraw). The host invalidates exactly what the moving tracks
require.

## Settling frames

A widget whose resting look differs from its moving look (a `Shape` snaps its
quad to the device grid only when its box is where its last draw put it)
asks for one more frame with `settle::ask(shell, reason)`. An ask is a plain
redraw request on the widget's shell: no root, no registration, no hook in
the application. It ends by itself, because the next frame finds the box
where the last draw put it. A container that reads its content's redraw
requests as changes (a cached `Layer`) runs the content's `update` inside
`settle::capture`, so a settling ask is not mistaken for a change. A layout
that moves on every frame keeps asking, as an animation that never ends
would: that is a bug of the layout.
