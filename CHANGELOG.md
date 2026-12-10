# Changelog

All notable changes to the four crates of this workspace are documented here.
The crates are released together with the same version. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[Semantic Versioning](https://semver.org/). Before 1.0, minor versions may
break the API; every break is listed under **Changed** or **Removed**.

## [Unreleased]

Upcoming `0.2.0` release (following the published `0.1.0` release). This
section lists what changed since `0.1.0` (the last prior snapshot on `master`
that applications could depend on through git was `2b25b50`, "document header
and button customization"). Each crate's README describes what it provides as a
whole.

The headline features are all nine items of the CSS work: general 2D
transforms, 3D transforms with preserve-3d contexts, CSS gradients, CSS filters
with `backdrop-filter`, CSS `box-shadow` / `text-shadow` with host
`ink_overflow`, CSS `mix-blend-mode` / `isolation` / `clip-path` / `mask`,
decorative strokes (`solid`, `double`, `dotted`, `dashed`, and $G^2$ `wavy`
lines plus pure-Rust cubic Bézier dashing), CSS scroll-driven animations
(`ScrollTimeline`, `ViewTimeline`, `TimelineRegistry`, `AnimationRange`,
`ViewInset`, and `FadingScrollable::scroll_timeline`), and CSS animation
composition & stacking (`CompositeOperation`, `IterationCompositeOperation`,
`Compose`, `Keyframes::partial`, `Motion::animate_with`, `AnimLayer` /
`Anim::compose`, deferred `TransformPose::animate` / `compose`, `Discrete<T>`,
and chronological event ordering with exact CSS `elapsedTime`), all on both
the wgpu and the tiny-skia backends, all animatable.

### Added

#### iced_animate

- **Transforms** (`transform`): CSS Transforms 1 and 2 as backend-free
  arithmetic. `TransformList` (`translate`, `rotate`, `scale`, `skew`,
  `matrix` and the 3D functions `translate_z`, `rotate_x`, `rotate_y`,
  `rotate_3d`, `scale_3d`, `perspective`, `matrix_3d`, …), `TransformOrigin`,
  `Affine` (2×3), `Matrix3d` (4×4, stored in `f64`; `new_f64`,
  `to_array_f64`), `Homography`, and `Transform`, which places a box and
  hit-tests it through perspective (`to_local`, `hits`, `map_bounds`).
  Interpolation follows CSS: matching functions blend one by one, the rest by
  matrix decomposition (2D, or 3D with a quaternion slerp).
  `transform::clip_near_edges` is the one near-plane cut shared by drawing,
  clipping, bounds and hit testing.
- **3D ordering** (`transform::scene`): `TransformStyle`,
  `BackfaceVisibility`, depth ordering of the planes of a preserve-3d context
  with BSP splitting of intersecting planes (`order_within`, `order_deep`,
  `Piece`, `order_pieces`, `Splitter`), a per-frame fragment `Budget`
  (`MAX_FRAGMENTS` = 4096; past it the rest is depth-sorted, nothing is
  dropped, and `Budget::is_exceeded` tells the host to hit-test with
  `front_most_in`), and `front_most` for hit testing.
- **Gradients** (`gradient`): CSS Images 3 and 4 gradients: linear, radial
  (circle and ellipse, every size keyword, explicit sizes, position) and
  conic, repeating variants, any number of stops, transition hints, every
  CSS Color 4 interpolation space with hue methods, missing components,
  gamut mapping, and premultiplied interpolation. `Gradient::resolve(size)`
  gives a `Resolved` with `sample(t, encoding)` and `sample_at(point,
  encoding)`; `gradient::bake` turns it into the segments the renderers
  draw.
- **Filters** (`filter`): CSS Filter Effects 1 and 2: `Filter` (`blur`,
  `brightness`, `contrast`, `grayscale`, `hue-rotate`, `invert`, `opacity`,
  `saturate`, `sepia`, `drop-shadow`), `FilterList`, `DropShadow`.
  `Filter::exact_eq`/`hash_exact` and `FilterList::exact_eq`/`hash_exact`
  compare programs bit for bit. `DropShadow::with_blur` takes σ; a CSS
  box-shadow or text-shadow blur radius r is σ = r / 2.
- **Shadows** (`shadow`, item 5): CSS Backgrounds 3 §7.1 `box-shadow` and CSS
  Text Decoration 3 §4 `text-shadow` as backend-free arithmetic: `BoxShadow`,
  `BoxShadowList`, `TextShadow`, `TextShadowList`, `BLUR_OUTSET_SIGMAS`
  (`3.5`), and `spread_radii`. Builders take CSS blur radius `r = 2σ`
  (`with_blur_radius`, `sigma()`), eagerly sanitise non-finite or negative
  inputs, compare bit for bit (`exact_eq`, `hash_exact`), and implement
  `Interpolate`, `Target`, and `Playable` (padding shorter lists with
  transparent zero shadows; inset vs outer switching discretely at 0.5;
  `Motion::to_with` accepts `ColorAnimation`).
- **Compositing, clipping and masking** (`compositing`, item 6): CSS
  Compositing 1 §9–11 (`BlendMode` with all 16 modes, `Isolation`, exact `f64`
  premultiplied encoded-sRGB `composite_srgb_premul_f64`), CSS Masking 1 §5 &
  CSS Shapes 1 (`ClipPath`, `ClipShape`, `Inset`, `ShapeRadius`, `FillRule`,
  `ResolvedClipPath`, exact point-in-shape hit-testing plus
  `Transform::hits_clipped`, and a zero-dependency 24-bit fixed-point analytic
  scanline rasteriser), and CSS Masking 1 §7 (`MaskList`, `MaskLayer`,
  `MaskSource`, `MaskMode`, `MaskComposite`, `MaskClip`, `MaskRepeat`,
  `MaskRepeatAxis`, `MaskSize`, `MaskDimension`, `ResolvedMaskTile`,
  encoded-sRGB Rec. 709 luminance, and bottom-to-top mask stack folding).
  `BlendMode` / `Isolation` implement discrete `Interpolate`; `ClipPath` and
  `MaskList` implement `Interpolate`, `Target`, and `Playable`.
- **Decorative strokes and pure-Rust path dashing** (`decoration`, `path::DashPattern`,
  item 7): backend-free cubic Bézier stroke dashing (`DashPattern`,
  `PathData::dashed`, `Path::line_dash` / `Path::dash_offset`) following SVG /
  Canvas 2D odd-length doubling, negative/large phase wrapping, zero-length
  dots, and closed-loop seam merging (bypassing iced 0.14's divergent
  `Stroke::line_dash` implementations); $G^2$ curvature-matched quarter-wave
  cubic Bézier wavy generator (`PathData::wavy`, `< 0.06%` vertical error,
  exact `f64` leading/trailing clipping); `StrokeCap`, `Wave` (`Animatable`),
  `DecorationStyle::{Solid, Double, Dotted, Dashed, Wavy}`, `DecorationLine`
  (`Interpolate`, `Target` with `ColorAnimation`, `Playable`, `to_path`,
  `ink_bounds`, `perpendicular_extent`, `exact_eq`/`hash_exact`), plus
  `geometry`-feature helpers (`DecorationLine::draw`, `PathData::to_geometry`,
  `PathData::stroke_into`, and the `widget::Decoration` / `widget::decoration`
  widget).
- **CSS values** (`values`): `Length` and `LengthPercentage`
  (`calc(px + %)` and `min()`/`max()`/`clamp()` expressions), resolved against
  a reference length and blended as CSS Values 4 §10.14 says.
- **Colour** (`color`): CSS Color 4 colour spaces, interpolation and Ray Trace
  gamut mapping.
- **One interpolation for every value**: `Interpolate` (`interpolate(&self,
  to, t, cx)`) with `InterpolateContext`, implemented for every `Animatable`
  and for `LengthPercentage`, `TransformList`, `TransformOrigin`,
  `FilterList`, `Gradient` and `GradientMix`. `Motion::transition` animates
  any `Interpolate` value through a 0→1 progress.
- **Structured animation**: `Motion::to` animates `LengthPercentage`,
  `TransformList`, `TransformOrigin`, `Gradient` and `FilterList` number by
  number, each number its own spring or ease that keeps its velocity across a
  retarget. `Motion::to_with` takes per-target options
  (`gradient::GradientAnimation`, `filter::FilterAnimation`, a reference box
  for transforms). Gradients follow CSS Images 4 §7.4: corresponding gradients
  move stop by stop, repeating ones meet in their common cycle, and the rest
  cross-fade.
- **CSS animations**: `Keyframes`/`Keyframe` (`@keyframes`, per-keyframe
  timing) and `Motion::animate(key, curve, keyframes)`; signed delays
  (`Delay::after`, `Delay::before`, `Curve::with_delay`), fill modes
  (`Curve::fill(Fill::{None, Forwards, Backwards, Both})`), fractional
  iteration counts (`Repeat::iterations(f32)`, `Repeat::count()`), CSS
  directions (`RepeatDirection`, `Repeat::with_direction`, `reverse`,
  `alternate_reverse`) and `Curve::INSTANT`.
- **Control and events**: `Motion::{set, cancel, pause, resume, seek,
  play_state, is_animating}` with `PlayState`; `Motion::drain_events()`
  returns `MotionEvent`s (`EventKind::{Run, Start, Iteration, End, Cancel}`)
  in order. CSS transitions shorten when reversed.
- **Scroll-driven animations** (`timeline`, item 8): CSS Scroll-Driven
  Animations Level 1 §3–§5 and Web Animations Level 2 §4.8.1 / §4.8.3 in `f64`
  precision: `ScrollTimeline` (`ScrollAxis::{Block, Inline, X, Y}`,
  `ScrollMetrics`), `ViewTimeline` (`ViewMetrics`, `ViewInset`, all six
  `ViewRangeName`s `Cover` / `Contain` / `Entry` / `Exit` / `EntryCrossing` /
  `ExitCrossing` covering `S <= V`, `S > V`, `S == 0`, and `V == 0`,
  `RangeOffset`, `AnimationRange`, inclusive upper endpoint at `100%`, and O(1)
  shared-scroller attachment via `from_scroller` / `set_subject`), lock-free
  `ArcSwap`-backed `TimelineRegistry` (`TimelineName` with `Borrow<str>`,
  forward references, weak/strong GC, cycle-guarded `attach_view`,
  `deactivate`, `remove`, `prune`, exposed on `Motion::timelines()` for
  zero-spin `Tier::Layout` invalidation), `Timeline`, `TimelinePhase`,
  `TimelineSample`, `TimelineOptions`, `evaluate_keyframes` (inactive timeline
  returning `base` regardless of `Fill`), `Anim::{from_timeline,
  from_timeline_with, on_timeline, driven_version}`,
  `TransformPose::{from_timeline, from_timeline_with}` (deferring percentage
  transform resolution to the widget's real layout box), `Progress::version` /
  `set_checked` / `tier` / `mark_tier`, and O(1) `driven_version` invalidation
  across `Sizer`, `Shape`, `PathShape`, and `Decoration`.
- **Animation composition, stacking and event ordering** (item 9): CSS
  Animations Level 2 (`animation-composition`) and Web Animations Level 1
  (`composite`, `iterationComposite`, neutral keyframes, multi-animation
  stacking, discrete animation, and event ordering):
  `CompositeOperation::{Replace, Add, Accumulate}`,
  `IterationCompositeOperation::{Replace, Accumulate}`, `Compose` across every
  CSS value type (saturated scalars/geometry, premultiplied sRGB `Color`,
  `LengthPercentage` with `MAX_CALC_NODES` fallback, `Position`,
  `TransformOrigin`, `TransformList` per CSS Transforms 2 §15 with 1-based
  scale and 2D/3D matrix decomposition, `FilterList` per CSS Filter Effects 1
  §8, `BoxShadowList`/`TextShadowList` per WPT rules, and `Replace` fallback on
  non-additive types), `Keyframe::with_composite`, `Keyframes::partial` and
  `Keyframes::sample_composed`, `AnimationOptions`, `Motion::animate_with`
  (in-place `base`/`context` updates without restart),
  `TimelineOptions::{with_composite, with_iteration_composite}`,
  `Timeline::evaluate_composed`, `Anim::from_timeline_composed`,
  `AnimLayer::{clock, timeline, anim, with_context}` and `Anim::compose`
  (bottom-to-top stacking with transparent skipping of outside-fill, inactive,
  and cancelled layers), deferred `TransformPose::{animate, compose}`,
  `Discrete<T>` (`Interpolate`, `Compose`, `Target`, `Playable`), and
  chronological `MotionEvent` ordering with exact CSS active `elapsedTime`.
- **Progress not driven by time**: `Progress` and `Anim::driven(&progress,
  f)`, a manual value driven by an external progress alongside `timeline`.
- **CSS easing**: `TimingFunction` (keywords, `cubic-bezier`, `steps` with
  every `StepPosition`, `linear()` built with `TimingFunction::linear(stops)`
  and its CSS fix-ups, `LinearStops`).
- `Playable`: `Motion::{play, enter, retire, get}` work for the CSS value
  types too.
- `Corners`: per-corner elliptical radii (CSS `border-radius`), animatable;
  `Corners::uniform(rx, ry)`, `Corners::ZERO`, `From<f32>`,
  `From<iced::border::Radius>`.
- `settle`: settling frames. A widget that drew something soft-edged because
  it moved asks for one more frame with `settle::ask(shell, reason)`; a
  container that reads its content's redraw requests as changes runs the
  content inside `settle::capture`. No root or application hook is needed.
- `motion_set!` fields may carry per-field options (`field: Ty => options`).
- `testing` feature: `iced_animate::testing` (a deterministic frame clock and
  `declare_at`) for tests of widgets built on the crate.

#### iced_texture_cache

- `Layer` (the former `Cached`) gained CSS compositing:
  - `transform`, `transform_origin` (item 1), and `perspective`,
    `perspective_origin`, `transform_style`, `backface_visibility` (item 2):
    projective compositing with perspective-correct sampling, near-plane
    clipping, depth ordering of preserve-3d contexts, and hit testing through
    the transform, on both backends.
  - `filter` and `backdrop_filter` with `backdrop(Backdrop::root() |
    Backdrop::of(source))` (item 4): every CSS filter function, animatable,
    on recorded content and on what lies behind the layer.
  - `box_shadow`, `text_shadow`, and `ink_overflow` (item 5): analytic
    closed-form rounded-rectangle box shadows (outer with border-box knockout,
    inset clipped to the border box, elliptical corners, spread, arbitrary
    list lengths, hybrid direct/surface compositing, adapting to
    `iced/web-colors`), independent multi-entry `text_shadow` over recorded
    alpha via `Pass::TextShadows`, and host-declared `ink_overflow(Padding)`
    feeding extent, culling, damage, and live/cached recording without
    flattening `Preserve3d`, isolating backdrops, or capturing pointer hits.
  - `mix_blend_mode`, `isolation`, `clip_path`, and `mask` (item 6): all 16
    W3C `BlendMode`s evaluated in gamma-encoded sRGB on both backends (with
    exact IEC 61966-2-1 linear/sRGB transfer on wgpu and `iced/web-colors`
    parity), `Isolation::{Auto, Isolate}` (isolating nested and root-level
    layers without blocking `Backdrop::root()`), analytic single-channel
    `R8Unorm` / `u8` alpha masks cached by semantic stamp with seamless
    chunking and 64 MiB LRU premultiplied mask-image decoding,
    `GroupMode::MaskedFilteredGroup` (`op == 6`) for hole-free
    `backdrop_filter` + `clip_path`/`mask` compositing, `clip_path` 2D/morph/3D
    hit-testing and native-overlay suppression, and transparent-mask pointer
    pass-through.
  - `border_radius` takes `impl Into<Anim<Corners>>`: elliptical and animated
    corner radii (an animated radius redraws the composite and never
    re-records). Overlapping radii scale down together as CSS Backgrounds 3
    says.
  - `culled_discovery(bool)`: opt-in culled discovery of nested layers inside
    stock iced containers.
- `GradientLayer` / `gradient(..)` (item 3): a CSS gradient as the fill of a
  rounded rectangle, with `corners`, `gradient_box`, `opacity` and `dither`;
  `GradientPaint` for renderers, taking a `Gradient`, `GradientMix` or
  `Resolved` (`impl Into<PaintSource>`).
- `DecorationLayer` / `decoration(..)`, `DecorationPaint`, `DecorationCache`,
  and `DecorationRenderer` (item 7): analytic device-space SDF renderer for
  `Solid`, `Double`, `Dotted`, `Dashed`, and $G^2$ `Wavy` decorative strokes on
  both backends (`shader/decoration.wgsl` 176-byte WebGL2-safe UBO directly in
  iced's render pass on wgpu, with cached CPU-tile fallback for overflow dash
  arrays exceeding 16 segments; retained strip rasters on tiny-skia), featuring
  `f64` endpoint rebasing and phase folding (zero drift past `33_554_436` px),
  energy-conserving sub-pixel hairlines, exact tangent/normal caps, `clip_ends`,
  `iced/web-colors` parity, `DisplayList` capture/replay, `Isolation::Isolate`
  preservation, and `Tier::Paint` selective `Layer` region invalidation on
  animation and `Drop`.
- **Scroll-driven animations** (item 8): re-exports `iced_animate::timeline`
  and its types at the crate root; `Layer` updates scroll- and view-driven
  composite and effect properties (`opacity`, `TransformPose::from_timeline`,
  `perspective`, `perspective_origin`, `filter`, `backdrop_filter`,
  `clip_path`, `mask`, `box_shadow`, `text_shadow`, `border_radius`,
  `mix_blend_mode`) without `Motion::tick` or view rebuild, invalidates
  enclosing parent surfaces when member `Layer` `backdrop_filter` or
  `perspective` changes, marks `perspective` / `perspective_origin` at
  `Tier::Composite`, and settles cleanly to `RedrawRequest::Wait` (including
  under `live_at_rest(true)` and `supersample_in_motion(true)`); `Frosted`
  tracks `driven_version()` for `opacity` and `border_radius` to selectively
  invalidate enclosing `Layer`s only on change.
- **Animation composition and stacking** (item 9): re-exports
  `CompositeOperation`, `IterationCompositeOperation`, `Compose`,
  `AnimationOptions`, `AnimLayer`, `Discrete`, and `TransformPose` at the crate
  root; `Layer` composites stacked clock + scroll/view-timeline `Anim::compose`
  and `TransformPose::compose` handles (including `%` transforms resolved
  against `bounds.size()`, hit-testing at composed positions, and transparent
  `Fill::None` / `Cancel` skips) at `Tier::Composite` with zero `own_cache`
  re-records and clean settle to `RedrawRequest::Wait`.
- `Stack` / `stack`: `iced::widget::Stack` whose layers only stack, so nested
  layers keep their overflow.
- Cross-window publication: `publishing`, `Publishing`, `PublicationScope`,
  `effect::Publisher` and the source-mapping types (`Mapping`,
  `SourceMapping`, `Fit`, `FitAlign`, `Anchor`, `DesktopOrigins`): one window
  reads a texture another window publishes.
- `Frosted::filter` (any filter chain over the source, not only a blur) and
  `Frosted::border_radius` with `Corners`.
- `Pager::fixed_layout(bool)`: the pages keep their layout and the slide
  happens in the composite (what `ContentStack` did). `Pager::filter_quality`
  takes `impl Into<Option<FilterQuality>>`.
- Native OpenGL support through wgpu's GL backend (desktop GL 4.3+ or
  GLES 3.1+, verified on Mesa): no `VIEW_FORMATS` or compute shaders needed.
- Renderer-side types: `ContextPlane` (one plane of a 3D context),
  `DisplayList`, `FrameError`, `FrameTarget` and `SnapshotRenderer`.

#### iced_luminate

- `kit`: pre-styled builders. `luminate.button(..)`, `icon_button(..)`,
  `input(..)`, `dropdown(..)`, `card(..)`, `tabs(..)` and
  `progress_bar(..)` return builders whose tokens are defaults any later
  builder call overrides; `sidebar`, `header`, `table` and `pager` return the
  widgets themselves, pre-styled. Builders convert with `.into()`.
- `Luminate::application(boot, update, view)`: iced's application builder
  with the fonts loaded, the kit's theme and default font set, and the view
  hosted in the kit's engine.
- The kit widgets are re-exported at the root of `iced_luminate::widget`
  (`Tabs`/`tabs`, `Dropdown`/`dropdown`, `Table`/`table`,
  `VirtualList`/`virtual_list`, `FadingScrollable`/`fading_scrollable`,
  `ErrorBubble`/`error_bubble`, `MultiBorder`/`multi_border`,
  `PickIndicator`/`pick_indicator`, `InteractionOverride`/`interaction_override`,
  `AnimatedText`/`animated_text`, `Header`/`header`, `Sidebar`/`sidebar`,
  `ProgressBar`/`progress_bar`), and `widget::compositing` holds the
  compositing vocabulary (including `BoxShadow`, `BoxShadowList`, `TextShadow`,
  `TextShadowList`, `BlendMode`, `Isolation`, `ClipPath`, `ClipShape`, `Inset`,
  `ShapeRadius`, `FillRule`, `MaskList`, `MaskLayer`, `MaskSource`, `MaskMode`,
  `MaskComposite`, `MaskClip`, `MaskRepeat`, `MaskRepeatAxis`, `MaskSize`,
  `MaskDimension`, `DecorationLayer`, `decoration`, `DecorationPaint`,
  `DecorationCache`, `DecorationRenderer`, `DecorationLine`, `DecorationStyle`,
  `StrokeCap`, `Wave`, and `DashPattern`) with Luminate's default `Theme` and
  `Renderer`.
- `iced_luminate::application` and `daemon` put every window's view in its
  publication scope.
- `Tabs`: `id(..)`; the bar is focusable, and Left/Right/Home/End select.
- `Table`: with `row_key`, the keyboard-active row follows its record when
  rows are sorted or filtered; `any_pending(bool)`.
- `fading_scrollable::glide_to(id, offset)`: a task that glides a
  `FadingScrollable` to an offset.
- **Scroll-driven animations** (item 8): `FadingScrollable::scroll_timeline`
  (repeatable for vertical and horizontal axes) synchronises layout, wheel, and
  smooth-scroll subpixel offsets into `ScrollTimeline`s with zero idle redraws;
  `AnimatedText` splits `driven_version()` by tier — layout (`SizeLayout::Live`
  / `Composited` `size`, `WeightLayout::Live` or `Composited` `weight`) and
  paint (`SizeLayout::Scaled` `size`, `WeightLayout::Snapped` `weight` outside
  `Composited`, and `opacity`), scaling from the recorded `shaped_size` and
  keeping driven snapped weights on the shaped path so paint-tier timelines
  update glyphs without relayout; and `widget::compositing` re-exports
  `timeline` and all scroll-/view-timeline types.
- **Animation composition and stacking** (item 9): `widget::compositing`
  re-exports `CompositeOperation`, `IterationCompositeOperation`, `Compose`,
  `AnimationOptions`, `AnimLayer`, `Discrete`, and `TransformPose`.
- Collapsible bars: `axis_spacing(column, row)`.
- `PaneGrid`/`pane_grid` work with Luminate's `Theme`.

### Changed

#### iced_animate

- **Breaking:** one easing vocabulary, the CSS `TimingFunction`.
  `Curve::ease(timing, duration)` takes it directly. Migrate
  `Easing::EaseInOut` to `TimingFunction::EASE_IN_OUT` (or a
  `CubicBezier(..)`); back, elastic and bounce eases become an overshooting
  `cubic-bezier` or `linear(..)` stops sampled from them.
- The built-in eased curves (`curves::COLLAPSE`, `FADE`) are CSS
  cubic-béziers close to the iced easings they used before: about the same
  pace, not identical.
- **One clock.** Animation time is real time at any frame rate, as on a CSS
  document timeline: a frame is charged the full time since the previous
  one, however long (there is no 1/15 s per-frame cap and no stall cap), so
  after a stall an animation is where real time puts it. The first frame
  after a declaration already moves. Values are a pure function of the
  clock. `Motion::wall_clock()` is removed.
- Colours animate premultiplied, as CSS says: a fade from transparent no
  longer darkens.
- `LengthPercentage` animation follows CSS Values 4 §10.14: a
  `min()`/`max()`/`clamp()` value animates as `calc((1 - p)·A + p·B)`, each
  end evaluated whole at the current reference size. `MAX_CALC_NODES` (1024)
  counts an expression as a tree.
- A non-interpolable change ("discrete" in CSS) switches at 50 % of an ease's
  progress, or at half of a spring's perceptual duration.
- `Curve::delay()` returns `Delay`; `Curve::delayed` takes `impl Into<Delay>`
  and is no longer `const` (use `with_delay(Delay::after(..))` in consts).
  `Repeat::runs()` is replaced by `count()`.
- A repeat on a spring curve is ignored (warned once); use keyframes.
- `TimingFunction::PiecewiseLinear` holds `LinearStops`; `TimingFunction`
  equality is bitwise on its parameters.
- `widget::Sized` is renamed `widget::Sizer`; `MAX_COMPONENTS` is renamed
  `INLINE_COMPONENTS` (values with more components are stored on the heap).
- `motion_set!` keeps each field's written visibility.
- `ColorAnimation` and `AnimLength` are `#[non_exhaustive]`, as are
  `transform::{Decomposed, Decomposed3d}` and the gradient enums
  (`Direction`, `Extent`, `CircleSize`, `EllipseSize`, `Ending`, `Shape`,
  `Item`, `Encoding`, `Geometry`).
- `Motion::get` returns `None` for a key of another type instead of
  panicking.
- `Host` adopts the window's scale factor unless the application set one;
  pixel snapping with no known factor warns once.
- `Matrix3d::is_backface_visible` is renamed `is_front_facing` (same meaning:
  `true` when the front faces the viewer).
- Singularity is exact: `Affine::is_singular`, `Matrix3d::is_singular` and
  the inverses fail only when no inverse fits in `f32` (before, any
  determinant below `1e-8` did), so `scale(1e-5)` still hit-tests and blends
  smoothly.
- `bounds_of` is replaced by `map_bounds(rect) -> Option<Rectangle>` on
  `Affine`, `Homography` and `Transform` (the old functions returned a NaN
  rectangle on failure).
- In HSL a hue is powerless only at 0 % saturation (CSS Color 4).
- `gradient::LineOffset` is opaque, with unit constructors (`fraction`,
  `percent`, `px`, `deg`); `Resolved` is encoding-agnostic and keeps its
  gradient and size.

#### iced_texture_cache

- **Breaking:** `Cached`/`cached()` is renamed `Layer`/`layer()`.
- **Breaking:** `TextureRenderer` is sealed: it is implemented for the stock
  wgpu, tiny-skia and `iced_renderer::Renderer` renderers only (its methods
  name crate-private types, so an outside implementation could never be
  completed). `TextureRenderer::filter_precision` and
  `Backend::filter_precision` are removed.
- wgpu adapters must offer fragment-stage storage buffers and 4 bind groups
  (desktop GL 4.3+, GLES 3.1+, Vulkan, Metal, DX12). An adapter without them
  (WebGL2, GLES 3.0) is refused with an explicit error, and iced's fallback
  compositor uses tiny-skia.
- Glass follows CSS: outside every layer, a root backdrop is everything
  painted before the pane (the window's clear colour and stock iced content
  included), as a page's canvas is in a browser. Each glass plane has one
  backdrop; when glass panes overlap each other in a cycle, painting order
  decides which sees which. `backdrop-filter` is not a grouping property, so
  a glass plane takes part in its parent's 3D context as one plane.
- A pane whose backdrop cannot be prepared draws its content over a
  transparent backdrop (with a warning) instead of disappearing. The reader
  budget is per pane (512 MiB).
- Root backdrops are no longer cached across frames; named and prepared
  backdrops are, with their previous filtered version.
- `frosted` and named reads show the source as of the previous frame
  (placement is current).
- 3D: the members of a flat layer culled as a hidden back are culled with it;
  a member flattened into a flat layer has its back judged in that layer's
  plane; a clip between a preserve-3d layer and its member flattens the
  member into the layer's plane (iced's `container(..).clip(true)` opens no
  clip and does not flatten).
- Mip reduction on wgpu is a hardware box filter in linear light (within 1–2
  levels of the previous exact integer path).
- Both backends run one gradient evaluator, so software and GPU agree by
  construction; software rasters are the same bytes however they are split
  into tiles. `GradientPaint::rasterize` takes an `encoding` argument.
- wgpu filter chains whose gains would show half-float rounding use 32-bit
  float intermediates where the device can render to them. Filters past the
  texture limit — mirrored backdrop filters included, using bounded windowed
  reductions — tile on the GPU whenever a tile side of at least 64 texels
  fits, falling back to the bounded streaming CPU executor only when no tile
  side ≥ 64 fits.
- Uncaptured wgpu errors are logged instead of panicking in release builds,
  and device loss is logged.
- A clip whose half-planes exceed the device's storage limit is not drawn and
  the error is logged.
- Errors a frame would repeat every frame are logged once per process. Two
  `Layer`s sharing one `TextureCache` in a window frame log a warning once;
  one widget state joining a layer twice in a pass is ignored after the
  first join.
- The cross-process GPU permit system is compiled only for tests and the
  `internal-testing` feature.
- Diagnostics are `log` records instead of environment switches: CPU span
  timings under the target `iced_texture_cache::timing` (trace), glass under
  `iced_texture_cache::glass`, the software renderer's frame entries under
  `iced_texture_cache::soft_entries`, pipeline build times at debug level.

#### iced_luminate

- **Breaking:** one theme, `iced_luminate::Theme`. The kit widgets no longer
  implement their `Catalog`s for `iced::Theme`; their `Theme` parameter
  defaults to Luminate's. Applications that used `iced::Theme::Light`/`Dark`
  with kit widgets switch to `Theme::LIGHT`/`DARK`.
- **Breaking:** the kit's builders replace the `descriptor` module and the
  `Luminate::*` methods that took descriptors (see **Added** and
  **Removed**). `Card::disable_background_shadow`/`disable_decorations` are
  `background_shadow(bool)`/`decorations(bool)`; `force_default_interaction`
  is `default_interaction()`.
- `Axis` and `ShadowSide` moved to `widget::collapsible_bar`.
- `Tabs`: every pushed child is a tab (indices are the caller's, empty
  children included); metrics take `impl Into<Pixels>`.
- `Dropdown`: a searchable menu leaves Home/End to the search field; Tab
  closes the menu in every mode; a disabled searchable dropdown ignores
  typing; scalar metrics take `impl Into<Pixels>`.
- `FadingScrollable`: every `scroll_curve` travels, with or without a
  `motion`; the default scroll curve is a 200 ms spring. It does not scroll
  from the keyboard.
- `ErrorBubble` is placed inside the visible region, hidden when its field is
  scrolled out of view, and drawn under an open dropdown menu.
- `MultiBorder::outer_thickness` takes `impl Into<Pixels>`.

#### iced_page_router

- `Shared`'s documentation now says that `with` and `update` hold the lock
  while their closure runs: the closure must not touch the same `Shared`.

### Removed

#### iced_animate

- `Easing` (iced's easing re-export), `TimingFunction::Easing`,
  `TimingFunction::from_easing`, `From<Easing> for TimingFunction` and
  `Curve::timing`.
- `curves::sharp` (use the curves in `curves`, or your own springs).
- The `Discrete` modes and the `discrete` fields of `GradientAnimation` and
  `FilterAnimation` (CSS's 50 % rule always applies).
- Renderer internals that were public: the `geometry`, `dither` and
  `premultiplied` modules, and the filter executor (`filter::Plan`, `Pass`,
  `ColorMatrix`, `Image`, `blur_alpha`, `Accuracy`, …;
  `FilterList::{plan, plan_exact, plan_with_max_work, extent, input_for}`).
  They live on as `#[doc(hidden)]` internals of the crates that draw.
- `gradient::Field`, `RadialWindow`, `BakedGeometry` and the per-pixel
  `Resolved` methods (`pixel`, `field`, `segments`, …); pixel filtering is
  the renderer's. `Gradient::resolve_for` is deprecated and doc-hidden.

#### iced_texture_cache

- `ContentStack` and `content_stack()`: use `Pager::fixed_layout(true)`.
- The radial-gradient layer (`Radial`, `RadialCache`, `RadialGradient`,
  `RadialRenderer`, `radial_gradient`): use `GradientLayer` with a radial
  `Gradient`.
- `ContextPlane::piece()`, `DisplayList::{from_payload, unreplayable,
  payload}` and `TextureCache::note_record` (crate-private now).
- WebGL2-only fallbacks (clip planes and gradient segments in textures) and
  the CPU coverage-mask clip fallback.
- Environment switches: `LUMINATE_TRACE_*`, `LUMINATE_STOCK_SOFTWARE`
  (use `testing::stock_software_frames`), `LUMINATE_BENCH_PIPELINES`,
  `LUMINATE_BENCH_CPU` and the culling probes.

#### iced_luminate

- `descriptor` (`Button`, `Input`, `Sidebar`, `Header`, `Card`, `Pager`,
  `ProgressBar`, `Tabs` as data): use the `kit` builders.
- The `ContentStack` alias and `content_stack` re-export from `widget`.
- The `settling_probe` and `stock_startup` examples.

### Fixed

- Culled discovery no longer drops a member whose blur, drop shadow or other
  ink reaches into view while its box does not.
- Layers that leave the tree leave the per-thread scene registry, and a
  layer's record of departed members is pruned: memory no longer grows with
  every layer ever shown.
- A content `draw` that unwinds no longer loses the layer's member list.
- Glass on a surface without `COPY_SRC` (some Wayland and Android swapchains)
  no longer panics: the frame is drawn offscreen and copied to the surface.
- A composite as wide as the texture limit no longer loses its last column on
  drivers that truncate fractional viewports.
- Readbacks on Intel GPUs (snapshot publication, renderer readbacks) no longer
  return stale bytes at the end of the buffer.
- Glass panes inside 3D contexts no longer show faint lines along BSP cuts or
  tile seams; glass reading a context no longer cuts off a warp that bulges
  past its content.
- wgpu 3D contexts with `FilterQuality::Snap`: plane edges are no longer half
  a pixel thin.
- A batch of 3D pieces with no plane is drawn in painting order instead of
  being dropped.
- 3D planes that share a whole edge (cube faces, folds) no longer let the
  background show through along it: the shared edge is drawn as one cut.
- Steep transition hints on long gradient lines are followed by the GPU (they
  were up to 55 levels off), and decimation never smooths a hard stop.
- Springs retargeted towards or away from huge targets keep the value they
  showed.
- `Table`: a row no longer stays pressed when a cell captures the release.
  Collapsed sidebars and headers no longer hover or press children that
  overflow the bar.

### Known issues

The current list, with reasons, is
[docs/known-issues.md](https://github.com/sonata-ltd/luminate/blob/master/docs/known-issues.md).
In short: a plane minified by perspective less than 16× is sampled without
mipmaps and can shimmer; 3D rotation blending takes the shorter arc; past the
per-frame 3D budget, crossing planes are depth-sorted instead of split;
filters past the texture limit fall back to the bounded streaming CPU executor
only when no GPU tile side ≥ 64 fits (such as a blur reach or mirrored-mean
box wider than the limit); a lost GPU
device is not recovered (restart the window); the GL backend draws meshes
without MSAA and filters at half-float precision; wgpu blends in linear light
and tiny-skia in encoded sRGB, so semi-transparent blends differ between the
backends.
