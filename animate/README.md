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
iced_animate = "0.1"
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
| `to(key, curve, target)` | Animate towards `target`; idempotent per rebuild. |
| `to_set(key, curve, set)` | Same for a `motion_set!` struct: every field gets its own track under one curve. |
| `play(key, curve, from, to)` | One-shot: restart from `from` every time it is called. |
| `enter(key, curve, from, to)` | Like `play`, but replays only the first time the key is seen. |
| `retire(key, curve, to)` | Start the exit animation; `presence(key)` reports `Exiting` then `Gone`. |
| `get::<T>(key)` | Look a track up without retargeting it. |
| `transition(key, curve, value)` | Animate a structured value (a `TransformList`) towards `value` through a 0→1 progress; idempotent, and a retarget starts from the current pose. |
| `host(content)` | Wrap the root of the view; ticks the engine on every redraw. |

`Motion::end_build()` and `Motion::collect()` are for hosts that are not the
provided widget: the first closes a build (tracks not touched since become
collectable), the second drops tracks nobody holds any more.
`Motion::track_count()` is for tests.

### Tiers

Every track has a `Tier` set by the widget that binds it: `Composite`
(redraw without recording cached textures again, used by
`iced_texture_cache::Cached`), `Paint` (redraw), `Layout` (relayout and
redraw). The host invalidates exactly what the moving tracks require. A track
no widget has marked yet is treated as `Paint`.

### Curves

`curves::SMOOTH`, `QUICK`, `BOUNCY`, and `STRUCTURAL` are springs. They keep
velocity across retargets and use a closed-form calculation, so any frame
interval is exact. `FADE` and `COLLAPSE` are eases. Build your own with
`Curve::spring(SpringParams::new(bounce, duration))` or
`Curve::ease(Easing::EaseInOut, duration)`; `.delayed(duration)` sets the
delay before the curve runs.

A spring's `duration` is a *perceptual* duration, calibrated exactly as
`SwiftUI`'s `Spring(duration:bounce:)` is — `stiffness = (2π / duration)²`,
`damping = (1 - bounce) · 4π / duration` — so a pair of numbers from Apple's
documentation or a `SwiftUI` prototype can be typed in unchanged. The spring
is about 99 % of the way there when the duration elapses; the invisible
remainder takes about half as long again.

The shipped springs run a little shorter than Apple's own, which are tuned for
touch, where a finger has already told the eye where things are going. A
pointer-driven interface reads the same motion as unhurried at these lengths.
`curves::sharp::{SMOOTH, QUICK, BOUNCY, STRUCTURAL}` is the same set about
1.6× brisker again, for interfaces that want to feel immediate. Switch a whole
interface, not half of one.

A curve can run more than once: `Curve::repeat(Repeat::forever().alternate())`
pulses, `Repeat::times(3).gap(ms)` plays three runs with a pause between.
`times(n)` counts runs in total. A curve repeating for ever asks for a frame
on every frame while it is on screen.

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
animated; resolved in `draw`. `widget::Sized` (`sized(content)`): a box whose
width, height, padding and collapse are animated; resolved in `layout`.
`widget::Host` (`host(motion, content)`): the clock. All three are generic over
iced's `Theme` and `Renderer`.

### Paths

A path cannot be animated as a value — it holds far too many numbers — so
what moves is a scalar and the geometry follows it where it is drawn
(`iced_animate::path`):

| anime.js | here |
|---|---|
| `createDrawable` | `path(&data).draw(Anim<DrawRange>)` |
| `morphTo` | `path(Arc<Morph>).progress(Anim<f32>)`, or `path(&target).morph(params)` to morph whenever the target changes |
| `createMotionPath` | `MotionPath::pose_at` / `offset_at`, fed a progress through `Anim::map` |

`PathData::parse` reads SVG path data (feature `svg-path`); the `path()`
widget needs the `geometry` feature and a renderer with iced's `canvas`.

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
decomposition — 2D, or 3D with a quaternion slerp. `Motion::transform`
animates a list through a progress from 0 to 1; its handle yields a
`TransformPose`, which the widget that knows the box resolves. An
interrupted transition starts from its resolved pose at interruption; its
new authored target continues to resolve against the current reference
box. Every handle on the key shares the ends behind a lock-free `ArcSwap`,
so a handle kept from before a retarget follows the new transition without
a jump.

### Values and gradients

`values` holds the CSS value types that resolve against a box: `Length`
(absolute) and `LengthPercentage`, which is an allocation-free affine
`Offset` (`calc(px + %)`) or a `min()`/`max()`/`clamp()` expression. Each is
resolved against a reference length its consumer supplies, and blends as CSS
Values 4 mixes.

`gradient` is CSS gradients as backend-free arithmetic: linear, radial and
conic, repeating, hints, every CSS Color 4 interpolation space, missing
components, and gamut mapping. `Resolved::pixel` gives the box-filtered
colour of a destination pixel. `iced_texture_cache` paints these on both of
its backends. `docs/design/gradient.md` pins the CSS drafts the semantics
follow and lists every extension and departure.

```
use iced_animate::gradient::{Gradient, Side};
use iced_core::{Color, Size};

let line = Gradient::linear(Side::Right)
    .stop(Color::BLACK)
    .stop(Color::WHITE)
    .resolve(Size::new(100.0, 10.0))
    .unwrap();
// Half way along, mid grey (sRGB, the default for iced colours).
let grey = line.sample(50.0);
assert!((grey[0] - 0.5).abs() < 1e-6);
```

Structured values — a `LengthPercentage` expression, a
`transform::TransformOrigin`, a `Gradient` — animate under `Motion::to`
number by number (*structured springs*): each number is its own spring (or
ease) and keeps its velocity across a retarget; parts a new target lacks fade
their coefficient to zero and are removed exactly once they rest there; parts
new in it enter at zero. Gradients follow CSS Images 4 §7.4: corresponding
gradients move stop by stop, repeating ones meet in their common cycle, and
the rest cross-fade, each weight a spring whose rendered value is clamped to
[0, 1] (so under overshoot the blend can hold still, then move back).
`Motion::gradient` adds the gradient box, a space for stop colours, and the
timing of §7.4's abrupt switch.

```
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

## Limitations

* Values are interpolated per component (`Animatable`, at most
  `MAX_COMPONENTS` = 4); a path and a transform list are animated through a
  progress instead (see Paths and Transforms, above), and there is still no
  keyframe or timeline animation.
* A `transition` restarts its progress at each retarget: it starts from the
  current pose but not with the previous run's velocity.
* Non-finite targets are replaced by the current value and logged as an error.
* A track is advanced only while a `Host` is in the view; without one, nothing
  moves. One `Motion` per window: two hosts ticking one engine in the same
  build is reported once and the second host is ignored for timing.
* An animation retargeted from rest first moves on the *second* frame after
  it. Frames are drawn on demand, so an interface at rest draws none, and the
  interval before an animation started is idle time rather than motion that
  was missed: the engine restarts its clock instead of spending it. Beyond
  that, one frame spends at most 1/15 s, so a stall resumes an animation
  where it stopped rather than landing it in a single step.

## Related crates

* [`iced_texture_cache`](https://crates.io/crates/iced_texture_cache): the
  compositor tier: `Cached` moves, scales and fades a recorded texture.
* [`iced_page_router`](https://crates.io/crates/iced_page_router): pages and
  history, independent of this crate.
* [`iced_luminate`](https://crates.io/crates/iced_luminate): a design kit built on
  all of the above.

Examples: `cargo run -p iced_animate --example tiers` (`ANIM_AUTOPLAY=1` flips
the demos every 1.5 s). The examples live in the
[repository](https://github.com/sonata-ltd/luminate/tree/master/animate/examples)
and are not part of the published crate. Changes are listed in the workspace
[CHANGELOG](https://github.com/sonata-ltd/luminate/blob/master/CHANGELOG.md).
