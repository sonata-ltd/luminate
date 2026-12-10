# `iced_animate`

Tree-external animation engine for [iced](https://iced.rs) 0.14: keyed
springs and eases that widgets resolve inside their own `layout` and `draw`,
so nothing publishes a message per frame.

## Minimal example

```rust
use iced::widget::column;
use iced::{Color, Element};
use iced_animate::widget::shape;
use iced_animate::{curves::SMOOTH, key, Motion};

struct App {
    motion: Motion,
    open: bool,
}

#[derive(Debug, Clone)]
enum Message {
    Toggle,
}

impl App {
    fn update(&mut self, message: Message) {
        match message {
            Message::Toggle => self.open = !self.open,
        }
    }

    fn view(&self) -> Element<'_, Message> {
        // Idempotent: an unchanged target is a touch, a changed one retargets
        // the spring without discarding its velocity.
        let width = self
            .motion
            .to(key!(), SMOOTH, if self.open { 240.0 } else { 40.0 });
        let fill = self.motion.to(
            key!(),
            SMOOTH,
            if self.open { Color::WHITE } else { Color::BLACK },
        );

        // The host is the clock: wrap the root of the view in it.
        self.motion
            .host(column![shape().width(width).height(40.0).fill(fill)])
            .into()
    }
}
```

Add to `Cargo.toml`:

```toml
[dependencies]
iced = "0.14"
iced_animate = "0.2"
```

## Concepts

### One rule

Read animated values inside a widget, not while building the view. `view()`
runs when application state changes, such as after a click. It does not run
for every frame. A value read there is a snapshot that stays fixed until the
next rebuild.
So `Motion` hands out `Anim<T>` handles instead of numbers, and the widgets in
this crate take `Anim<T>` (or `AnimLength`) rather than `f32`.

### Keys

Animation state lives outside the widget tree, addressed by a `MotionKey`.
`key!()` derives one from the call site; `key!(id)`, `key!("width")` add
discriminators so one call site can own several tracks. `MotionKey::unique()`
mints a fresh key for widget-owned state; `MotionKey::with(&value)` and
`salted(u64)` derive keys by hand. Tree state is positional and disappears
when an element leaves the view; a keyed track survives both, which is what
makes exit animations possible.

### Vocabulary

| Call | Meaning |
|---|---|
| `to(key, curve, target)` | Animate any `Target` (`Animatable` values, `TransformList`, `LengthPercentage`, `TransformOrigin`, `Gradient`, `FilterList`, `BoxShadowList`, `TextShadowList`, `ClipPath`, `MaskList`, `DashPattern`, `DecorationLine`) towards `target`; idempotent per rebuild. |
| `to_with(key, curve, target, options)` | Same with explicit per-target options (`Option<Size>` for `TransformList`, `GradientAnimation` for `Gradient`, `FilterAnimation` for `FilterList`, `ColorAnimation` for `BoxShadowList` / `TextShadowList` / `DecorationLine`). |
| `to_set(key, curve, set)` | Same for a `motion_set!` struct: every field gets its own track under one curve. |
| `play(key, curve, from, to)` | One-shot: restart from `from` every time it is called. |
| `enter(key, curve, from, to)` | Like `play`, but replays only the first time the key is seen. |
| `retire(key, curve, to)` | Start the exit animation; `presence(key)` reports `Exiting` then `Gone`. |
| `set(key, value)` | Jump to `value` at once, stopping any motion (CSS `transition: none`). |
| `get::<T>(key)` | Look a track up without retargeting it. |
| `transition(key, curve, value)` | Animate a custom `Interpolate` value towards `value` through a 0→1 progress; idempotent, and a retarget starts from the current pose. |
| `animate(key, curve, keyframes)` | Play a `Keyframes` list (CSS `@keyframes`) under the curve's duration, delay, repeat and fill. |
| `animate_with(key, curve, keyframes, base, options)` | Play composed `Keyframes` (`CompositeOperation`, `IterationCompositeOperation`, `Keyframes::partial` neutral endpoints) against `base`. |
| `Anim::compose(base, layers)` | Stack clock, timeline, and `Anim` layers (`AnimLayer::{clock, timeline, anim}`) bottom-to-top onto `base`. |
| `pause`, `resume`, `seek`, `cancel`, `play_state` | Control a key's animation (CSS `animation-play-state`, `currentTime`, cancelling). |
| `drain_events()` | What happened since the last call, sorted chronologically with exact CSS active `elapsedTime`: `MotionEvent`s of kind `Run`, `Start`, `Iteration`, `End` and `Cancel`. |
| `timelines()` | Access the `TimelineRegistry` for named CSS scroll/view timelines, automatically dirtying `Host` layout on `Tier::Layout` changes with zero idle frames. |
| `host(content)` | Wrap the root of the view; ticks the engine on every redraw. |

`Motion::end_build()` and `Motion::collect()` are for hosts that are not the
provided widget: the first closes a build (tracks not touched since become
collectable), the second drops tracks nobody holds any more.
`Motion::track_count()` is for tests.

### Tiers

Every track has a `Tier` set by the widget that binds it: `Composite`
(redraw without recording cached textures again, used by
`iced_texture_cache::Layer`), `Paint` (redraw), `Layout` (relayout and
redraw). The host invalidates exactly what the moving tracks require. A track
no widget has marked yet is treated as `Paint`.

### Curves

`curves::SMOOTH`, `QUICK`, `BOUNCY`, and `STRUCTURAL` are springs. They keep
velocity across retargets and use a closed-form calculation, so any frame
interval is exact. `FADE` and `COLLAPSE` are eases. Build your own with
`Curve::spring(SpringParams::new(bounce, duration))` or
`Curve::ease(timing, duration)`, where `timing` is a `TimingFunction` (CSS
Easing Functions Levels 1 & 2: the keywords `EASE`, `EASE_IN`, `EASE_OUT`,
`EASE_IN_OUT`, `STEP_START`, `STEP_END`, plus `Linear`, `CubicBezier`,
`Steps` with a `StepPosition`, and `linear()` stops through
`TimingFunction::linear`). `Curve::INSTANT` jumps. `.delayed(duration)` sets
the delay before the curve runs; a `Delay` may be negative (`Delay::before`),
which starts the run part of the way in, as a negative CSS delay does.
`.fill(Fill::..)` chooses what shows during the delay and after the end (CSS
`animation-fill-mode`; the default is `Fill::Both`).

```rust
use std::time::Duration;
use iced_animate::{Curve, Delay, Repeat, TimingFunction};

let pulse = Curve::ease(TimingFunction::EASE_IN_OUT, Duration::from_millis(600))
    .with_delay(Delay::before(Duration::from_millis(150)))
    .repeat(Repeat::iterations(2.5).alternate());
assert_eq!(pulse.repetition().count(), 2.5);
```

A spring's `duration` is a *perceptual* duration, calibrated exactly as
`SwiftUI`'s `Spring(duration:bounce:)` is — `stiffness = (2π / duration)²`,
`damping = (1 - bounce) · 4π / duration` — so a pair of numbers from Apple's
documentation or a `SwiftUI` prototype can be typed in unchanged. The spring
is about 99 % of the way there when the duration elapses; the invisible
remainder takes about half as long again.

The shipped springs run a little shorter than Apple's own, which are tuned for
touch, where a finger has already told the eye where things are going. A
pointer-driven interface reads the same motion as unhurried at these lengths.

An eased curve can run more than once:
`Curve::repeat(Repeat::forever().alternate())` pulses,
`Repeat::times(3).gap(ms)` plays three runs with a pause between (`gap` is an
extension; CSS has none), and `Repeat::iterations(1.5)` stops half way
through the second run (a fractional CSS `animation-iteration-count`).
`times(n)` counts runs in total. A curve repeating for ever asks for a frame
on every frame while it is on screen. A spring has no length, so a repeat on
a spring curve is ignored (with a warning) and the spring runs once; use
keyframes under an ease instead.

### Keyframes, composition, control and events

`Keyframes` is CSS `@keyframes`: `Keyframe::new(offset, value)` entries, each
optionally `.eased(timing)` and `.with_composite(op)` (`CompositeOperation::{Replace,
Add, Accumulate}`), plus `Keyframes::partial` for omitted `0.0`/`1.0` neutral
endpoints resolving to the underlying value. Play a list with
`Motion::animate(key, curve, keyframes)` or `Motion::animate_with(key, curve,
keyframes, base, AnimationOptions)` (configuring `CompositeOperation`,
`IterationCompositeOperation::{Replace, Accumulate}`, and `InterpolateContext`),
or stack clock tracks, scroll/view timelines, and existing `Anim<T>` handles
bottom-to-top with `AnimLayer::{clock, timeline, anim}` and
`Anim::compose(base, layers)` (or `TransformPose::animate` /
`TransformPose::compose` for deferred percentage-bearing transform lists).
Outside-fill, inactive, and cancelled layers are skipped transparently. Wrap
any `Clone + Send + Sync + 'static` type in `Discrete<T>` for CSS discrete
animation (switching at `t = 0.5` with `Replace` fallback under composition).
A running animation can be paused, resumed, sought (`seek` takes a time into
the run, its delay included), cancelled or set, and `Motion::drain_events`
reports `MotionEvent`s sorted chronologically by exact event time with exact
CSS active `elapsedTime` (see `docs/design/composition.md`).

```rust
use std::time::Duration;
use iced_animate::{
    Anim, AnimLayer, AnimationOptions, CompositeOperation, Curve,
    IterationCompositeOperation, Keyframe, Keyframes, Motion, Repeat,
    TimingFunction, key,
};

let motion = Motion::new();
let pulse = Curve::ease(TimingFunction::Linear, Duration::from_millis(100))
    .repeat(Repeat::times(2));
// Partial keyframe list: omitted 0% acts as a neutral underlying keyframe.
let delta = Keyframes::partial([Keyframe::new(1.0, 10.0_f32)]).unwrap();
let layer = AnimLayer::clock(
    &motion,
    key!(),
    &pulse,
    delta,
    AnimationOptions::new()
        .with_composite(CompositeOperation::Add)
        .with_iteration_composite(IterationCompositeOperation::Accumulate),
);
let stacked = Anim::compose(5.0_f32, [layer]);
assert_eq!(stacked.target(), 25.0);
```

Every animatable value implements `Interpolate`: a pure blend
`interpolate(&to, t, &InterpolateContext)` with no engine behind it. It is
what transitions, keyframes and externally driven timelines evaluate.
`timeline` implements CSS Scroll-Driven Animations Level 1 (`ScrollTimeline`,
`ViewTimeline` across all six `ViewRangeName`s with `ViewInset`,
`AnimationRange` / `RangeOffset`, and `TimelineRegistry` with forward
references and O(1) `attach_view`), evaluated in `f64` and bound through
`Anim::from_timeline`, `Anim::from_timeline_with`, `Anim::on_timeline`, or
`TransformPose::from_timeline` (for percentage-bearing transform lists).
`Progress` + `Anim::driven(&progress, f)` remain available for custom manual
progress handles. Driven handles expose an O(1) `Anim::driven_version()` so
widgets invalidate only when the driver changes and stay completely idle while
stationary (see `docs/design/scroll-timeline.md`):

```rust
use iced_animate::timeline::{ScrollAxis, ScrollMetrics, ScrollTimeline};
use iced_animate::{Anim, Keyframe, Keyframes};

let scroll = ScrollTimeline::new(ScrollAxis::Y);
let fade = Keyframes::new([
    Keyframe::new(0.0, 0.0_f32),
    Keyframe::new(0.5, 1.0),
    Keyframe::new(1.0, 1.0),
]);
let opacity = Anim::from_timeline(&scroll, fade);
scroll.update(ScrollMetrics::vertical(50.0, 300.0, 100.0));
assert_eq!(opacity.get(), 0.5);
```

### Widget-owned values

`Motion` is for values that outlive the widget tree. A value that lives in a
widget's own state — a scroll offset — can hold a `Spring` or a `Decay`
directly and `tick(dt)` it on every frame, with no host involved. `Decay` is
exponential friction for a fling: it keeps the velocity it was given, loses
`Decay::NORMAL_RATE` of it per second, and comes to rest at `rest()`. Both
take an absolute tolerance (`is_settled_within`), since a tolerance relative
to the value is too loose on a long axis.

### Widgets

`widget::Shape` (`shape()`): a rectangle whose fill, radius and border are
animated; resolved in `draw`. `widget::Sizer` (`sized(content)`): a box whose
width, height, padding and collapse are animated; resolved in `layout`.
`Sizer` requires its renderer to implement `DeviceGrid` — enable the matching
`wgpu` and/or `tiny-skia` features on `iced_animate` when using iced's stock
renderer. `widget::Host` (`host(motion, content)`): the clock. All three are
generic over iced's `Theme` and `Renderer`.

`Corners` holds CSS `border-radius` corners, elliptical ones included
(`Corners::uniform(rx, ry)`). It animates as its eight radii and converts from
an `f32` or an iced `border::Radius`.

### Settling frames

A widget whose resting appearance differs from its moving one (a
`widget::Shape` snaps its quad to the device grid only once its box stands
still) asks for one more frame with `settle::ask(shell, reason)` when it drew
soft-edged because it moved. The ask is a plain redraw request, so it needs
no root and no wiring in the application, and it ends on its own: the next
frame draws the widget at rest and asks for nothing. A container that reads
its content's redraw requests as changes (an `iced_texture_cache` layer) runs
the content's `update` inside `settle::capture`, so that a settling ask is not
taken for new content.

### Paths

A path cannot be animated as a value — it holds far too many numbers — so
what moves is a scalar and the geometry follows it where it is drawn
(`iced_animate::path`):

| anime.js | here |
|---|---|
| `createDrawable` | `path(&data).draw(Anim<DrawRange>)` |
| `morphTo` | `path(Arc<Morph>).progress(Anim<f32>)`, or `path(&target).morph(params)` to morph whenever the target changes |
| `createMotionPath` | `MotionPath::pose_at` / `offset_at`, fed a progress through `Anim::map` |

`PathData::parse` reads SVG path data (feature `svg-path`); `PathData::dashed(&DashPattern)`
slices cubic Béziers in pure Rust with SVG/Canvas 2D odd-length doubling, negative/large
offsets, zero-length dots, and closed-loop seam merging; `PathData::wavy(start, end, Wave)`
builds $G^2$ curvature-matched quarter-wave cubic Béziers (`< 0.06%` vertical error); and
the `path()` / `decoration()` widgets (`path().line_dash(..).dash_offset(..)`,
`widget::Decoration`) need the `geometry` feature and a renderer with iced's `canvas`.

### Transforms

`iced_animate::transform` is CSS's transform model, 2D and 3D, as plain
arithmetic on `iced_core` types, with no renderer behind it. `TransformList`
is a `<transform-list>` built with `translate`, `rotate`, `scale`, `skew`,
`matrix` and their 3D counterparts (`translate_z`, `rotate_x`, `rotate_y`,
`rotate_3d`, `scale_3d`, `perspective`, `matrix_3d`…); percentages are kept
as `Offset`s until the box is known; `TransformOrigin` is
`transform-origin`. `Affine` (2D) and `Matrix3d` (4×4) are the maps, with
composition, inverse and `around(origin)`; `Transform` places a box and
hit-tests it through perspective: `to_local(rect, point)` and
`hits(rect, point)`.

```rust
use iced_animate::transform::{Affine, TransformList};
use iced_core::{Degrees, Point, Rectangle, Size};

let bounds = Rectangle::new(Point::ORIGIN, Size::new(100.0, 20.0));
let from = TransformList::new().rotate(Degrees(0.0));
let to = TransformList::new().rotate(Degrees(270.0));
// Matching functions interpolate one by one: halfway is 135°, not a blend
// of two matrices that would lose the turn. A remainder that must blend as
// a matrix is resolved against the box given here.
let half = from.interpolate_at(&to, 0.5, bounds.size());

let map: Affine = half
    .to_affine(bounds.size())
    .expect("a 2D list")
    .around(bounds.center());
assert!(map.hits(bounds, map.map_point(Point::new(90.0, 10.0))));
```

Interpolation follows CSS Transforms 1 §9 and Transforms 2 §13–14: the
shorter list is padded with identity functions, pairs are interpolated while
they share a name or a primitive, and the remainder is blended by matrix
decomposition — 2D, or 3D with a quaternion slerp. `Motion::to` (or
`Motion::to_with` with an optional `Option<Size>` reference box) animates a
`TransformList` through a progress from 0 to 1; its handle yields a
`TransformPose`, which the widget that knows the box resolves. An
interrupted transition starts from its resolved pose at interruption; its
new authored target continues to resolve against the current reference
box. Every handle on the key shares the ends behind a lock-free `ArcSwap`,
so a handle kept from before a retarget follows the new transition without
a jump.

### Values, gradients, filters and shared CSS modules

`values` holds the CSS value types that resolve against a box: `Length`
(absolute) and `LengthPercentage`, which is an allocation-free affine
`Offset` (`calc(px + %)`) or a `min()`/`max()`/`clamp()` expression. Each is
resolved against a reference length its consumer supplies, and blends as CSS
Values 4 mixes.

`gradient` is CSS gradients as backend-free arithmetic: linear, radial and
conic, repeating, hints, every CSS Color 4 interpolation space, missing
components, and gamut mapping. `Gradient::resolve(size)` gives a `Resolved`
gradient: `sample(t, encoding)` and `sample_at(point, encoding)` are the exact
colour at a position on the gradient line or a point of the box, and
`gradient::bake` turns it into the piecewise-linear ramp a renderer filters
per pixel. `filter` is CSS Filter Effects 1 (`Filter`, `FilterList`,
`DropShadow`) as used values, with their animation. `shadow` is CSS `box-shadow` and `text-shadow` (CSS Backgrounds 3 §7.1, CSS
Text Decoration 3 §4): `BoxShadow`, `BoxShadowList`, `TextShadow`, and
`TextShadowList`, taking CSS blur radius `r = 2σ` (`with_blur_radius`), spread
distance, and `inset`, with Web Animations list interpolation and
spread-radius geometry. `compositing` is CSS `mix-blend-mode`, `isolation`,
`clip-path`, and `mask` (CSS Compositing 1 §9–11, CSS Masking 1 §5 & §7, CSS
Shapes 1, CSS Backgrounds 3 §3.4 / §3.6 / §3.9): all 16 `BlendMode`s with
exact `f64` gamma-encoded sRGB reference compositing, `Isolation`, `ClipPath`
(`inset`, `circle`, `ellipse`, `polygon`, `path`) with exact point-in-shape
hit-testing (`Transform::hits_clipped`) and a zero-dependency 24-bit
fixed-point analytic scanline rasteriser, and `MaskList` / `MaskLayer`
(images, gradients, animated `GradientMix`, `Alpha`/`Luminance`/`MatchSource`,
`MaskSize`, `MaskRepeat`, `MaskClip`, and bottom-to-top `MaskComposite`).
`decoration` is CSS decorative strokes (`DecorationLine`, `DecorationStyle::{Solid,
Double, Dotted, Dashed, Wavy}`, `Wave`, `StrokeCap`) paired with `path::DashPattern`:
backend-free geometry, `to_path` / `ink_bounds`, structured animation (`Interpolate`,
`Target` with `ColorAnimation`, `Playable`), and optional `geometry::Frame` helpers
(`DecorationLine::draw`, `widget::decoration`).
`iced_texture_cache` paints gradients, filters, shadows, blend modes,
clip-paths, masks, and analytic decorative strokes on both its wgpu and software
backends, with shared evaluators. `docs/design/gradient.md`,
`docs/design/filter.md`, `docs/design/shadows.md`, `docs/design/compositing.md`,
`docs/design/decorative-strokes.md`, `docs/design/scroll-timeline.md`, and
`docs/design/composition.md` pin
the CSS drafts the semantics follow and list every extension and departure.

`color` (CSS Color 4 colour spaces, interpolation and Ray Trace gamut mapping)
and `TimingFunction` / `StepPosition` (CSS Easing Functions Levels 1 & 2) are
public too.

```rust
use iced_animate::gradient::{Encoding, Gradient, Side};
use iced_core::{Color, Size};

let line = Gradient::linear(Side::Right)
    .stop(Color::BLACK)
    .stop(Color::WHITE)
    .resolve(Size::new(100.0, 10.0))
    .unwrap();
// 50 px along the 100 px line: mid grey in the sRGB storage encoding.
let grey = line.sample(50.0, Encoding::Srgb);
assert!((grey[0] - 0.5).abs() < 1e-6);
```

Structured values — a `LengthPercentage` expression, a
`transform::TransformOrigin`, a `Gradient`, a `FilterList` — animate under
`Motion::to` number by number (*structured springs*): each number is its own
spring (or ease) and keeps its velocity across a retarget; parts a new target
lacks fade their coefficient to zero and are removed exactly once they rest
there; parts new in it enter at zero. Gradients follow CSS Images 4 §7.4:
corresponding gradients move stop by stop, repeating ones meet in their common
cycle, and the rest cross-fade, each weight a spring whose rendered value is
clamped to [0, 1] (so under overshoot the blend can hold still, then move
back). A change that cannot interpolate switches half way, as CSS's discrete
animation does. Pass `gradient::GradientAnimation` or
`filter::FilterAnimation` to `Motion::to_with` to configure the reference box
or the colour interpolation space.

```rust
use iced_animate::gradient::{Gradient, Side};
use iced_animate::{Motion, curves, key};
use iced_core::{Color, Degrees};

let motion = Motion::new();
let from = Gradient::linear(Side::Right).stop(Color::BLACK).stop(Color::WHITE);
let to = Gradient::linear(Degrees(45.0)).stop(Color::WHITE).stop(Color::BLACK);
let _ = motion.to(key!(), curves::SMOOTH, from);
// The handle reads a `GradientMix`: here one gradient, moving leaf by leaf.
let fill = motion.to(key!(), curves::SMOOTH, to);
assert!(fill.get().as_single().is_some());
```

## Feature flags

The animation engine and path math build with no features or renderer backend.

- `geometry` — the `path()` widget for compatible renderers, including custom renderers.
- `svg-path` — `PathData::parse` for SVG path data.
- `wgpu`, `tiny-skia` — enable the same backends here as in your iced
  application when using `sized()` or `path()` with iced's renderer. These
  features supply the `DeviceGrid` and (with `geometry`) `widget::MeshSupport`
  implementations. With `wgpu`, a path seen through a moving
  `.perspective(...)` is tessellated once in the flat and only its vertices
  are projected per frame.
- `x11`, `wayland` — pass-throughs to `iced_tiny_skia`, which on Linux does
  not build without a platform. An iced application already enables them
  through `iced`; they matter only when the crate is built alone.
- `testing` — `iced_animate::testing`: a deterministic frame clock and
  declaration instants (`testing::declare_at`) for the tests of widgets built
  on this crate. Enable it in `[dev-dependencies]` only.

## Limitations

* `Animatable` values are interpolated per component on a single track,
  storing up to `INLINE_COMPONENTS` (= 4) scalars inline with no heap
  allocation and spilling larger values onto the heap; a path or
  `TransformList` is animated through a 0→1 progress instead (see Paths and
  Transforms, above).
* A progress-based transition (`Motion::to` on `TransformList`, or
  `Motion::transition`) restarts its progress at each retarget: it starts from
  the current pose, not with the previous run's velocity.
* Non-finite targets are replaced by the current value and logged as an error.
* A track is advanced only while a `Host` is in the view; without one, nothing
  moves. One `Motion` per window: two hosts ticking one engine in the same
  build is reported once and the second host is ignored for timing.
* Animation time is real time, as on a CSS document timeline: values are a
  function of the clock, the same at any frame rate. A frame is charged the
  whole time since the previous one, so after a stall (an occluded window, a
  pipeline compiling) an animation is where real time puts it, and a run
  shorter than the stall has finished. After an idle stretch (no frames,
  because nothing moved) a run starts at the instant it is declared, and the
  first frame after it already moves.

## Related crates

* [`iced_texture_cache`](https://crates.io/crates/iced_texture_cache): the
  compositor tier: `Layer` moves, scales, transforms and fades a recorded
  texture.
* [`iced_page_router`](https://crates.io/crates/iced_page_router): pages and
  history, independent of this crate.
* [`iced_luminate`](https://crates.io/crates/iced_luminate): a design kit built on
  all of the above.

Examples: `cargo run -p iced_animate --example tiers` (`ANIM_AUTOPLAY=1` flips
the demos every 1.5 s). The examples live in the
[repository](https://github.com/sonata-ltd/luminate/tree/master/animate/examples)
and are not part of the published crate. Changes are listed in the workspace
[CHANGELOG](https://github.com/sonata-ltd/luminate/blob/master/CHANGELOG.md).
