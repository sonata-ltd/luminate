# Scroll-Driven Animations

CSS Scroll-Driven Animations Level 1 (`scroll()`, `view()`, named timelines,
`view-timeline-inset`, and `animation-range`) in `iced_animate::timeline`,
re-exported from `iced_texture_cache` and `iced_luminate::widget::compositing`,
and integrated across every animated widget and compositing layer with zero
idle-frame cost.

## Architecture

- **`animate/src/timeline/mod.rs`:** `TimelinePhase::{Before, Active, After}`,
  `TimelineSample`, `TimelineOptions`, the `Timeline::{Scroll, View, Progress}`
  sum type, and pure Web Animations Level 2 keyframe evaluation
  (`evaluate_keyframes`).
- **`animate/src/timeline/scroll.rs`:** `ScrollAxis::{Block, Inline, X, Y}`,
  `ScrollMetrics`, `ScrollTimeline`, the lock-free `TimelineSlot`
  (`ArcSwap<SlotState>` + monotonic `AtomicU64` version + `AtomicU8` tier),
  `RegistrySignal` (zero-spin layout dirtying), and shared `f64` range sampling
  (`sample_range`).
- **`animate/src/timeline/view.rs`:** `ViewRangeName::{Cover, Contain, Entry,
  Exit, EntryCrossing, ExitCrossing}`, `ViewInset`, `ViewMetrics`,
  `RangeOffset`, `AnimationRange`, `ViewTimeline` (standalone via `update`, or
  O(1) shared-scroller via `from_scroller` / `set_subject`), and exact `f64`
  view-progress evaluation (`evaluate_view`).
- **`animate/src/timeline/registry.rs`:** `TimelineName` (interned `Arc<str>`
  with `Borrow<str>` for zero-allocation `&str` updates) and `TimelineRegistry`
  (forward references, weak/strong GC, cycle-guarded O(1) `attach_view`,
  `deactivate`, `remove`, and `prune`).
- **`animate/src/value.rs` & `animate/src/transform/pose.rs`:**
  `Anim::from_timeline`, `Anim::from_timeline_with`, `Anim::on_timeline`,
  `Anim::driven_version`, `DrivenTracker`, and `TransformPose::from_timeline` /
  `from_timeline_with` (deferring percentage-bearing transform list resolution
  until the widget supplies its layout box).
- **`animate/src/engine.rs`:** `Motion::timelines(&self) -> &TimelineRegistry`,
  bridging `Tier::Layout` timeline updates into `TickStatus::layout_invalid`
  without spinning the animation clock.
- **`texture_cache` & `luminate`:** `Layer` (composite properties,
  `effects_hash` including `backdrop_filter` and `perspective_matrix`),
  `GradientLayer`, `DecorationLayer`, `Frosted`, `AnimatedText`, and
  `FadingScrollable::scroll_timeline`.

## Semantics baseline

Drafts pinned against the W3C CSS and Web Animations specifications:

| Spec | Used for |
|---|---|
| CSS Scroll-Driven Animations Level 1 §3 (`scroll()`, `scroll-timeline-*`) | `ScrollAxis` (`block`/`inline`/`x`/`y`), `ScrollTimeline`, scroll-progress calculation `offset / (content - viewport)`, inactive timeline when `content <= viewport` |
| CSS Scroll-Driven Animations Level 1 §4 (`view()`, `view-timeline-*`) | `ViewTimeline`, `ViewInset` (`view-timeline-inset` start/end `<length-percentage>`), all six `ViewRangeName`s (`cover`, `contain`, `entry`, `exit`, `entry-crossing`, `exit-crossing`) for `S <= V`, `S > V`, `S == 0`, and `V == 0` |
| CSS Scroll-Driven Animations Level 1 §5 (`animation-range`) | `RangeOffset`, `AnimationRange` (`normal`, named ranges, `<range> <length-percentage>` start/end endpoints, cross-range spans such as `entry 0%` to `exit 100%`) |
| Web Animations Level 2 §4.8.1 & §4.8.3 | Inactive timeline yielding unresolved current time (no animation effect regardless of `animation-fill-mode`), `Before` / `Active` / `After` phase boundaries, inclusive upper endpoint at `100%` when the active range reaches the end of the timeline, iteration mapping, direction reversal, and the CSS `before` flag for `steps()` easing |
| CSS Animations Level 1 & CSS Easing Functions 1–2 | `Keyframes<T>`, per-keyframe timing functions, `TimelineOptions` (`TimingFunction`, `Repeat`, `Fill`, `InterpolateContext`), discrete switching at `0.5` |

Readings (`INTERP`), extensions (`EXT`) and departures (`DEPART`):

| Kind | What |
|---|---|
| INTERP | In iced's horizontal-tb writing mode, `ScrollAxis::Block` resolves to vertical (`Y`) and `ScrollAxis::Inline` resolves to horizontal (`X`). |
| INTERP | `TimelineOptions::new()` defaults to CSS Animations Level 1 (`TimingFunction::Linear`, `Repeat::ONCE`, `Fill::None`). Convenience builders `Anim::from_timeline` and `TransformPose::from_timeline` use `Fill::Both` with `base = keyframes.at(0.0)` because no separate underlying value is supplied; use `*_with` when an explicit underlying `base` or `Fill::None` is required. |
| INTERP | On a finite progress timeline, `Repeat::forever()` plays a single cycle across `0..=1` (an infinite iteration count over a zero-duration/percentage-based timeline cannot divide progress by $\infty$). |
| INTERP | Named view ranges on `AnimationRange` are ignored by `ScrollTimeline`: only their `<length-percentage>` offsets resolve against the scroll range. |
| DEPART | CSS `timeline-scope` tree-scoping and `scroll(nearest | root | self)` DOM ancestry resolution belong to the layout/style host (such as `iced-css`); `iced_animate` provides the named `TimelineRegistry` and lock-free handles that a host resolves scopes into. |
| EXT | `ViewTimeline::from_scroller` / `TimelineRegistry::attach_view` link any number of view timelines to a single scroll slot so scrolling updates one slot in O(1); `Anim::on_timeline` exposes raw `Option<TimelineSample>` to custom closures; `FadingScrollable::scroll_timeline` synchronises multiple timelines directly from iced's scroll container. |
| EXT | CSS `animation-composition` (`CompositeOperation::{Replace, Add, Accumulate}`) and `IterationCompositeOperation` are supported via `TimelineOptions::with_composite` / `with_iteration_composite`, `Anim::from_timeline_composed`, `TransformPose::from_timeline_with`, and multi-layer stacks (`Anim::compose` / `TransformPose::compose` with `AnimLayer::timeline`; see `docs/design/composition.md`). |

## Exact `f64` mathematics

All timeline arithmetic executes in `f64` before clamping and narrowing the
final `TimelineSample::{progress, raw_progress}` to `f32`, eliminating
catastrophic cancellation on long scroll documents.

### Shared range sampler (`sample_range`)

Given scroll offset $o$, active range endpoints $[s, e]$, and the timeline's
$100\%$ endpoint $T_{\text{end}}$ (all finite `f64`):

1. Let $\Delta = e - s$. If $\Delta$ is non-finite, return `None`.
2. **Zero or inverted span ($\Delta \le 0$):**
   - If $o < s$: `Before`, `progress = 0.0`, `raw_progress = 0.0`.
   - If $o \ge s$: `After`, `progress = 1.0`, `raw_progress = 1.0`.
3. **Positive span ($\Delta > 0$):**
   $$p_{\text{raw}} = \frac{o - s}{\Delta}, \qquad p = \operatorname{clamp}(p_{\text{raw}}, 0, 1).$$
   The phase follows Web Animations Level 2 §4.8.3 (inclusive upper boundary):
   $$\text{phase} = \begin{cases} \text{Before} & o < s, \\ \text{Active} & s \le o < e \;\lor\; (o = e \;\land\; e \ge T_{\text{end}}), \\ \text{After} & \text{otherwise.} \end{cases}$$

When `animation-range` reaches the end of the timeline ($e \ge T_{\text{end}}$,
for instance `normal` or `exit 100%`), landing at $100\%$ remains `Active` at
`progress = 1.0` even under `Fill::None`. When the range stops short of the end
($e < T_{\text{end}}$, for instance `entry 100%` or `0% 50%`), reaching $o = e$
enters `After` so `Fill::None` reverts to `base` while `Fill::Forwards` /
`Fill::Both` holds the final keyframe.

### `ScrollTimeline`

Along the resolved axis, let $(o, C, P)$ be `(offset, content_len, viewport_len)`
in `f64`.

- **Inactive (`None`):** if any scalar is non-finite, $C < 0$, $P < 0$, or
  $R = C - P \le 0$ (non-scrollable container).
- **Range endpoints:**
  $$s = \text{range.start.offset.resolve\_wide}(R), \qquad e = \text{range.end.offset.resolve\_wide}(R).$$
- **Sample:** `sample_range(o, s, e, R)`.

### `ViewTimeline`, `ViewInset`, and the six named ranges

Along the resolved axis, let $(o, C, P)$ be the scroller's `(offset, content_len,
viewport_len)`, $(y_s, S)$ the subject box's `(pos, len)` in scroll-content
coordinates, and $(i_{\text{start}}, i_{\text{end}})$ the `ViewInset` edges
resolved against the scrollport length $P$ via `LengthPercentage::resolve_wide(P)`.

Define the effective scrollport length:

$$V = P - i_{\text{start}} - i_{\text{end}}.$$

Positive insets shrink $V$; negative insets (outsets) expand $V$.

- **Inactive (`None`):** if any input or resolved inset is non-finite,
  $C < 0$, $P < 0$, $S < 0$, $C - P \le 0$, $V < 0$, or $V + S \le 0$.
- **Four anchor scroll offsets:**
  $$\begin{aligned}
  o_{\text{cover,start}} &= y_s - (P - i_{\text{end}}) && \text{(subject start meets effective scrollport end),} \\
  o_{\text{cover,end}}   &= y_s + S - i_{\text{start}} && \text{(subject end meets effective scrollport start),} \\
  o_{\text{end-aligned}} &= o_{\text{cover,start}} + S && \text{(subject end meets effective scrollport end),} \\
  o_{\text{start-aligned}} &= o_{\text{cover,end}} - S && \text{(subject start meets effective scrollport start).}
  \end{aligned}$$

Notice that $o_{\text{cover,end}} - o_{\text{cover,start}} = V + S$ and
$o_{\text{start-aligned}} - o_{\text{end-aligned}} = V - S$. Therefore every
named range is given uniformly for all $S, V \ge 0$ (with $V + S > 0$) by:

| `ViewRangeName` | Range $[r_{\text{start}}, r_{\text{end}}]$ | Span ($S \le V$) | Span ($S > V$) | Degenerate ($S = 0$) | Degenerate ($V = 0$) |
|---|---|---|---|---|---|
| `Cover` | $[o_{\text{cover,start}},\; o_{\text{cover,end}}]$ | $V + S$ | $V + S$ | $V$ | $S$ |
| `Contain` | $[\min(o_{\text{end-aligned}}, o_{\text{start-aligned}}),\; \max(o_{\text{end-aligned}}, o_{\text{start-aligned}})]$ | $V - S$ | $S - V$ | $V$ | $S$ |
| `Entry` | $[o_{\text{cover,start}},\; \min(o_{\text{end-aligned}}, o_{\text{start-aligned}})]$ | $S$ | $V$ | $0$ (`Before`→`After`) | $0$ (`Before`→`After`) |
| `Exit` | $[\max(o_{\text{end-aligned}}, o_{\text{start-aligned}}),\; o_{\text{cover,end}}]$ | $S$ | $V$ | $0$ (`Before`→`After`) | $0$ (`Before`→`After`) |
| `EntryCrossing` | $[o_{\text{cover,start}},\; o_{\text{end-aligned}}]$ | $S$ | $S$ | $0$ (`Before`→`After`) | $S$ |
| `ExitCrossing` | $[o_{\text{start-aligned}},\; o_{\text{cover,end}}]$ | $S$ | $S$ | $0$ (`Before`→`After`) | $S$ |

When $S \le V$, `Entry` coincides with `EntryCrossing` and `Exit` coincides with
`ExitCrossing`. When $S > V$ (subject taller than the effective scrollport),
`Contain` measures the interval during which the subject completely covers the
scrollport (span $S - V$), `Entry` / `Exit` stop when the subject first fills
the scrollport (span $V$), and `EntryCrossing` / `ExitCrossing` track the full
edge crossing (span $S$). When $S = 0$ (zero-height marker) or $V = 0$
(collapsed effective viewport with $S > 0$), zero-span ranges fall cleanly
through `sample_range`'s $\Delta \le 0$ step rule without dividing by zero.

Each `RangeOffset { range, offset }` resolves against its named range (defaulting
`None` to `ViewRangeName::Cover`):

$$\text{resolve}(r, \ell) = r_{\text{start}} + \ell.\text{resolve\_wide}(r_{\text{end}} - r_{\text{start}}).$$

Finally, `evaluate_view` calls
`sample_range(o, resolve(range.start), resolve(range.end), o_cover_end)`.

## Inactive-timeline contract

Per Web Animations Level 2 §4.8.1, an inactive timeline produces an unresolved
current time (`Timeline::sample() == None`). `evaluate_keyframes` returns
`base.clone()` immediately — **regardless of `TimelineOptions::fill`** (`Fill::Both`
never paints keyframe `0%` or `100%` when the timeline is inactive).

A timeline yields `None` whenever:
- it has never received metrics (including forward-referenced handles before
  registration),
- it has been explicitly deactivated (`deactivate()`, `clear_subject()`, or
  `TimelineRegistry::remove()`),
- its scroll container has no scroll range (`content <= viewport`),
- its attached scroller is inactive or non-scroll,
- any metric, inset, or resolved endpoint is non-finite, or
- for a view timeline, `subject < 0`, `V < 0`, or `V + S <= 0`.

When a handle holds `TransformPose::from_timeline` / `from_timeline_with`, the
`Option<TimelineSample>` is captured lazily and evaluated inside
`TransformPose::resolve(reference)` with `options.context.reference` populated
from the widget's real layout bounds, so mismatched transform lists containing
percentage translations (for example `translate(100%, 0)` → `rotate(90°)`)
decompose accurately against the laid-out box.

## Lock-free `TimelineSlot` and `TimelineRegistry`

### `TimelineSlot`

Every `ScrollTimeline` and `ViewTimeline` wraps an `Arc<TimelineSlot>` holding:
- `state: ArcSwap<SlotState>` — wait-free atomic loads during `layout`,
  `update`, and `draw` with zero mutex contention;
- `version: AtomicU64` — bumped **only** when `SlotState::exact_eq` detects a
  bitwise change (distinguishing `-0.0` / `+0.0` and treating `NaN` bit patterns
  as equal to themselves), so redundant reports from layout or scroll events
  never trigger spurious invalidations;
- `tier: AtomicU8` — monotonically raised (`fetch_max`) by bound widgets to the
  highest `Tier` (`Composite < Paint < Layout`) reading the slot;
- `registry_signal: Option<Arc<RegistrySignal>>` — notifies the owning
  `TimelineRegistry` on state changes.

### `TimelineRegistry`

`TimelineRegistry` maps interned `TimelineName(Arc<str>)` (implementing
`Borrow<str>`) to `RegistryEntry { strong: Option<Arc<TimelineSlot>>, weak: Weak<TimelineSlot> }`:

- **Forward references:** `registry.scroll(name, axis)` and
  `registry.view(name, axis)` return handles backed by a weak-only slot without
  marking `name` as strongly registered (`contains(name) == false`). Handles
  start inactive (`sample() == None`).
- **Zero-allocation updates:** `update_scroll`, `update_view`, and `attach_view`
  look up `&str` via `Borrow<str>`, upgrading any existing weak slot into
  `strong` so pre-existing consumer handles activate on the very next read
  without rebuilding views.
- **Lifecycle & GC:**
  - `deactivate(name)` sets the slot to `SlotState::Inactive` while keeping
    `strong` registered.
  - `remove(name)` deactivates the slot, clears `strong`, and immediately
    erases the map entry if `weak.strong_count() == 0`. If consumer handles
    still exist, the weak link stays intact so a later re-registration of `name`
    reconnects them automatically.
  - `prune()` reaps dead weak-only entries whose consumer handles have dropped.
- **O(1) `attach_view` & cycle safety:** `attach_view(name, scroller_name, …)`
  stores `SlotState::AttachedView { scroller: Arc<TimelineSlot>, … }` directly
  referencing the scroller's slot. Updating the scroller once updates every
  attached view timeline in O(1). `TimelineSlot::version()` mixes the view
  slot's version with its scroller's version
  (`slot_v.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ scroller_v`), and `mark_tier`
  propagates the view's `Tier` onto the scroller slot. Self-references
  (`name == scroller_name`) and transitive cycles (`references_slot`, capped at
  `MAX_CHAIN_DEPTH = 64`) are rejected with `false` without mutating state.
- **Zero-spin layout dirtying (`Motion::timelines()`):** Every `Motion` owns a
  `TimelineRegistry` exposed via `Motion::timelines()`. When a slot whose
  marked tier is `Tier::Layout` changes state, `RegistrySignal::notify(true)`
  atomically sets `layout_dirty`. On the next `Motion::tick`,
  `take_layout_dirty()` ORs that flag into `TickStatus::layout_invalid` without
  marking `has_active` or asking for continuous frames, so `Host` relays out
  once and immediately returns to idle.

## `driven_version()` O(1) invalidation contract

Externally driven handles (`Progress` and `Timeline`) report `is_animating() == false`
so nothing ever polls at 60 Hz while a scroll container is stationary. Instead,
`Anim::driven_version() -> Option<u64>` exposes an O(1) atomic version digest
that widgets compare across frames:

| Widget | Crate | How timeline changes invalidate | Idle behaviour |
|---|---|---|---|
| `Layer` | `iced_texture_cache` | Reads composite properties (`transform`, `opacity`, `warp`, `morph`) and computes `effects_hash` (covering `filter`, `backdrop_filter`, `box_shadow`, `text_shadow`, `clip_path`, `mask`, `border_radius`, `mix_blend_mode`, and `perspective_matrix`) on `RedrawRequested`; invalidates enclosing parent surfaces only when composite or `effects_hash` changes. | `RedrawRequest::Wait` immediately (or after one settling frame when `transform` moved under `live_at_rest` / `supersample_in_motion`). |
| `GradientLayer` | `iced_texture_cache` | Evaluates resolved `GradientPaint` in `update`; invalidates only its own region in enclosing `Layer`s and requests a redraw when the paint changes. | `RedrawRequest::Wait` on stationary frames. |
| `DecorationLayer` | `iced_texture_cache` | Builds `DecorationPaint` and checks bitwise `exact_eq` + shrink intrinsic extent in `update`; selectively invalidates its own ink footprint (and layout if shrink thickness changed). | `RedrawRequest::Wait` on stationary frames. |
| `Frosted` | `iced_texture_cache` | Seeds and compares `(opacity.driven_version(), corners.driven_version())` in `layout` / `update`; selectively invalidates its own region in enclosing `Layer`s when versions advance. | `RedrawRequest::Wait` on stationary frames. |
| `Shape`, `Sizer`, `PathShape`, `Decoration` | `iced_animate` | `DrivenTracker` hashes layout-tier and paint-tier `driven_version()`s (`combine_driven_versions`), seeded in `layout` and checked in `update`; calls `invalidate_layout()` only when layout versions change and `request_redraw()` only when layout or paint versions change. | `RedrawRequest::Wait` on stationary frames (inside `Layer::auto_invalidate(true)`, re-records once on change and goes idle). |
| `AnimatedText` | `iced_luminate` | Splits `driven_version()` by tier: `DrivenLayoutVersions` (`SizeLayout::Live` / `SizeLayout::Composited` `size`, `WeightLayout::Live` or `SizeLayout::Composited` `weight`) invalidates layout and requests a redraw; `DrivenPaintVersions` (`SizeLayout::Scaled` `size`, `WeightLayout::Snapped` `weight` outside `Composited`, and `opacity`) requests a redraw only — scaling from the recorded `shaped_size` and keeping driven snapped weights on the shaped path so glyphs update at paint tier without relayout. | `RedrawRequest::Wait` on stationary frames. |
| `FadingScrollable` | `iced_luminate` | `.scroll_timeline(tl)` (repeatable for vertical + horizontal axes) synchronises `(offset, content_size, viewport_size)` in `layout` and `update` (including subpixel smooth-scroll glides); requests a redraw only when `ScrollTimeline::update` returns `true`. | Zero spurious redraws while stationary. |

## Host integration recipe (`iced-css`)

A CSS layout/style host integrates scroll- and view-driven animations without
implementing any progress, range, inset, or phase math:

```rust,no_run
use iced_animate::timeline::{
    AnimationRange, ScrollAxis, ScrollMetrics, TimelineOptions, ViewInset,
};
use iced_animate::transform::{Offset, TransformList, TransformPose};
use iced_animate::values::LengthPercentage;
use iced_animate::widget::shape;
use iced_animate::{Anim, Fill, Keyframes, Motion};
use iced_core::{Degrees, Point, Rectangle, Size};
use iced_texture_cache::{Element, layer};

// 1. Reuse the registry owned by `Motion` so `Tier::Layout` timelines dirty
//    `Host`'s layout automatically with zero idle frames.
let motion = Motion::new();
let timelines = motion.timelines().clone();

// 2. Style resolution (safe in any tree order — forward references start
//    inactive and render `base` until the scroller/subject mounts):
let hero_scroll = timelines
    .scroll("--page", ScrollAxis::Block)
    .with_offsets(LengthPercentage::fraction(0.0), LengthPercentage::fraction(0.5));

let card_view = timelines
    .view("--card-reveal", ScrollAxis::Block)
    .with_range(AnimationRange::entry());

let opacity = Anim::from_timeline_with(
    &card_view,
    Keyframes::between(0.0_f32, 1.0),
    1.0_f32, // CSS underlying computed opacity when timeline is inactive / before range
    TimelineOptions::new().with_fill(Fill::None),
);

// Use `TransformPose::from_timeline` whenever keyframes include `%` transforms:
let parallax = TransformPose::from_timeline(
    &hero_scroll,
    Keyframes::between(
        TransformList::new().translate(Offset::with_fraction(0.0), 0.0),
        TransformList::new()
            .translate(Offset::with_fraction(0.25), 0.0)
            .rotate(Degrees(6.0)),
    ),
);

// 3. Scroll container layout / scroll callback: publish raw geometry once.
timelines.update_scroll("--page", ScrollMetrics::vertical(120.0, 2000.0, 800.0));

// 4. Subject layout callback: attach once per subject layout change (O(1) on
//    subsequent scrolls — no need to touch subjects when only scroll offset moves).
timelines.attach_view(
    "--card-reveal",
    "--page",
    ScrollAxis::Block,
    Rectangle::new(Point::new(0.0, 900.0), Size::new(320.0, 240.0)),
    ViewInset::uniform(LengthPercentage::fraction(0.1)),
);

// 5. Unmount / display: none cleanup:
//    timelines.remove("--card-reveal");
//    timelines.prune();

let card: Element<'_, ()> = layer(shape()).opacity(opacity).transform(parallax).into();
let _ = card;
```

No progress division, range clamping, inset arithmetic, or `Fill::None` fallback
logic lives in the host; `iced_animate` and `iced_texture_cache` handle
everything lock-free from raw geometry snapshots.
