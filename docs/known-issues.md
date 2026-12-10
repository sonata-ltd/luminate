# Known issues and design boundaries

Open items and intentional boundaries of the current release. Fixed defects
are listed in `CHANGELOG.md`.

## Design boundaries

### Content changes an explicit `.cache(handle)` `Layer` cannot detect

A `Layer` records its texture again when its cache is invalidated, when its
layout size, scale factor or supersample factor changes, when the draw-time
theme (`iced_core::theme::Base`) or base `renderer::Style` changes, when its
content reacts to an event (`auto_invalidate(true)`), or when its content's
widget tree changes shape above nested layers. An uncached `layer(content)`
(without `.cache(handle)`) also refreshes automatically on every view rebuild
while still reusing its texture across idle redraws and compositor-tier
animations.

When you attach an explicit `.cache(handle)` to persist a texture across view
rebuilds, iced gives every stateless widget the same tag, so replacing a
stateless widget with another of the same child count, changing text or
container colours with the same layout bounds and theme, or driving a
paint-tier `Motion` track inside a cached subtree without an event is invisible
to `Layer`. Call `TextureCache::invalidate` (or `invalidate_region`) for such
updates, or bind the animation on the `Layer` itself.

### Process-wide settings

- `iced_texture_cache::set_filter_quality`, `iced_animate::set_scale_factor`
  and `iced_animate::settle::set_quads_snap` are process-wide: two windows or
  two embedded hosts cannot hold different values. Per-widget overrides
  exist for the filter quality (`Layer::filter_quality`,
  `Pager::filter_quality`).
- `iced_texture_cache`'s renderers report their own window's scale through
  `DeviceGrid`. Stock iced renderers have no per-window scale query and fall
  back to `iced_animate::scale_factor`, which is process-wide. A `Host`
  adopts the window's scale factor from iced's `Rescaled` event unless the
  application set one.

### Far-grid and extreme-coordinate limits

- **Tiled layer grids:** a tiled `Layer` addresses a window of up to 2²⁴
  texels per side around the visible region. Within 2²² texels of a logical
  target's origin, windowed recordings share one device grid; past it,
  windows record from their own corner, because `f32` pixel centres lose
  half-texel precision past 2²³.
- **Far gradients:** gradients stay exact to the `f64` reference within 2⁴⁰
  device pixels (about 1.1 × 10¹² px). Beyond that, up to `f32::MAX`, repeat
  phase and sub-stop placement are unspecified, while drawing stays
  panic-free, repeatable and bounded to valid gradient colours.
- **Collapsed transforms:** a transform with no inverse that `f32` can hold
  (a determinant of exactly zero, such as `scale(0)` or a 90° skew) draws
  nothing and disables hit testing, as in CSS. A merely tiny map
  (`scale(1e-5)`) is invertible and behaves normally.

### Cross-backend colour spaces

With `iced`'s `web-colors` feature off (recommended), wgpu blends in linear
light (`CACHE_FORMAT = Rgba8UnormSrgb`) while stock `iced_tiny_skia` blends
in sRGB-encoded bytes, so translucent colours differ between the backends by
design (by up to about 54 levels where translucent planes overlap in a 3D
context). If another crate enables `iced/web-colors` through feature
unification, `iced_texture_cache` switches `CACHE_FORMAT` to `Rgba8Unorm`
and emits sRGB-encoded gradients to match `iced_wgpu`. CSS filters evaluate
in Filter Effects' premultiplied encoded-sRGB working space on both
backends.

### Backdrops, frosted glass and feedback

- **Root backdrops follow CSS:** with no backdrop root above a pane, its
  backdrop is everything painted in the window before it, the window's clear
  colour and stock iced content included. A `drop-shadow` backdrop filter
  over an opaque clear therefore shows no shadow. Root backdrops are
  filtered again on every drawn frame (they are not cached across frames).
- **Named reads are one frame behind:** `frosted(source)` and
  `Backdrop::of(source)` read the source's immutable frame-boundary
  snapshot, so they show its content as of the previous frame (its
  placement is current). Before a source completes its first frame, readers
  draw a transparent backdrop. Removing a source closes its snapshot at frame
  `N + 1`; if no layer draws in a later frame of that window, cleanup waits
  until one does or the renderer drops.
- **Feedback settling:** a named read whose source encloses the pane has a
  deliberate one-frame delay and asks for frames until consecutive snapshots
  compare identical. Oscillating feedback keeps running; a pixel change that
  arrives on the exact stopping frame without an invalidation or event is
  picked up at the next redraw.
- **Glass cycles:** when glass planes are each partly behind the other, the
  cycle is broken by painting order: the earlier-painted plane does not see
  the later ones.
- **Mirrored edges of transformed panes:** for a pane that is not
  axis-aligned on screen, the mirror box is the screen-space bounding box of
  its border box.
- **A pane that cannot be prepared** (over its 512 MiB reader budget, or an
  invalid filter) draws its own content over a transparent backdrop, with a
  warning in the log.

### Stacking, culling, overlays and platforms

- **Z-order:** anything drawn after a `Layer` inside the same parent layer
  renders beneath the cached texture (iced's layer stack). Put overlapping
  siblings in a `stack`, which gives each child its own layer.
- **Overflowing members:** stock `iced::widget::Stack` opens clipping layers
  over its viewport and cuts overflowing member layers. Use
  `iced_texture_cache::Stack` (`stack!`, re-exported as
  `iced_luminate::widget::stack`) when nested layers must overflow.
- **Culled discovery:** `Layer::culled_discovery(true)` works with stock and
  third-party containers through `Widget::operate`. A custom widget that
  shifts its children during `draw` without announcing
  `Operation::scrollable` makes the layer fall back to a full traversal.
- **Overlays:** native overlays (a `pick_list` menu) open at their owning
  widget's projected layout position; the popup itself is not rotated or
  skewed.
- **Software backend:** `Layer::genie` is drawn on tiny-skia as a scale
  towards the anchor corner (an affine stand-in for the warp).
- **Platforms:** native platforms only (Linux, macOS, Windows). WebAssembly
  is not supported.

## Backend limits

- **Adapter requirements:** the wgpu backend needs fragment-stage storage
  buffers (`DownlevelFlags::FRAGMENT_STORAGE`) and 4 bind groups. Desktop GL
  4.3+ / GLES 3.1+ and every Vulkan, Metal and DX12 adapter have them. An
  adapter without them (WebGL2, GLES 3.0) is refused with an explicit error,
  and iced's fallback compositor uses tiny-skia.
- **Native GL backend** (`WGPU_BACKEND=gl`, verified on Mesa GL 4.6):
  - no MSAA: wgpu-hal 27's GL resolve honours the last scissor and would
    lose meshes, so canvas and path meshes are drawn single-sampled, with
    aliased edges on GL only;
  - no `Rgba32Float` render targets: filter chains that would run on full
    floats run on `Rgba16Float`, a few levels less precise under high gain;
  - an adapter without compute shaders skips the area hash and the texture
    comparison: every area counts as changed (correct, but no work is
    skipped).
- **Device loss is not recovered.** It is logged. `iced_winit` 0.14 creates
  the compositor once and has no device-lost path, so recovery would mean
  rebuilding every cache, glass graph and image inside `present`; the
  application must restart its window.
- **Filters past the texture limit** (8192 texels by default) tile on the GPU
  — mirrored backdrop filters included, using bounded windowed reductions —
  whenever a tile side of at least 64 texels fits. When no tile side ≥ 64
  fits (for example, a blur whose reach itself exceeds the limit, or a
  mirrored-mean blur over a box wider than the limit), execution falls back to
  the bounded streaming CPU executor, within one level of the GPU result.
- **Clips past the storage limit:** a composite whose clip half-planes exceed
  the device's storage-buffer limit (millions of planes) is not drawn, and
  the error is logged.

## 3D

- **Perspective-minified planes:** a plane in a 3D context minified by
  perspective, but less than 16 times, is sampled at its full-resolution
  level (bilinear or Catmull-Rom), so a receding surface can shimmer.
  Browsers alias here too.
- **Rotation blending:** 3D decomposition blends rotations along the shorter
  arc (`Quaternion::slerp`); the pseudo-code of CSS Transforms 2 §13.1.2 does
  not negate (`Quaternion::slerp_raw`). The difference shows only for
  decomposed rotations more than half a turn apart; pairs of named rotations
  are not affected.
- **Ordering budget:** past `MAX_FRAGMENTS` (4096) pieces per frame of one
  context, the remaining planes are depth-sorted by centroid instead of
  split, so crossing planes can draw in the wrong order there. A warning is
  logged once and `Budget::is_exceeded` reports it.

## Animation

- **Repeats on springs are ignored** (with a warning once): springs keep
  velocity across retargets and have no fixed run length. Use keyframes for
  a repeating motion.
- **One engine per window:** one `Motion` per window. Two hosts
  ticking one engine in the same build are reported once, and the second is
  ignored for timing.

## Performance notes

- **Gradient cross-fade snapshots** are rasterised on the UI thread when a
  deep cross-fade freezes its oldest terms (about 7–11 ms on wgpu and
  21–31 ms on tiny-skia for a 600×120 box of 2–3 terms), lazily per tile and
  in parallel by rows.
- **Gradient shading** costs about 2–10 ms above a solid fill for a
  full-window gradient at 1600×1200 on an integrated GPU.
- **Rounded gradient corners:** interleaved `TIMESTAMP_QUERY` measurements on
  Intel(R) Graphics (ARL) (Mesa 26.3.1) across the five un-cached boxes of the
  luminate Gradients page give a `corners = 0` baseline of about `0.72 ms`
  (down from about `0.84 ms` after removing eager `select()` / unguarded
  `pow()`), `corners = 16` with `8×8` arc sampling at about `2.72 ms` (down
  from about `2.87 ms`, adding about `+0.40 ms` per box), and `corners = 16`
  with `4×4` arc sampling at about `1.20 ms`. That confirms roughly 77% of the
  rounded-corner cost comes from the `8×8` sub-cell loop on arc-cut corner SIMD
  waves (`2.27×` against `4×4`, matching the ~2.3× cycle ratio), which `4×4`
  sampling cannot match on minified corners; total frame time stays well under
  16.7 ms and accuracy is kept deliberately.

## Widgets

- `FadingScrollable` does not scroll from the keyboard.
- `Table::scroll_to_row` on a `Shrink` table does not scroll (the table has
  no scrollable of its own): scroll the enclosing scrollable instead.

## Open investigations

### Unreproduced wgpu simulator hang in the luminate widget tests

Observed once under heavy machine contention: two sidebar collapse tests
(`a_vertical_sidebar_collapses_its_width_and_keeps_children_below_the_header`
and
`a_horizontal_sidebar_collapses_its_height_and_keeps_children_right_of_the_header`)
spun for over 11 minutes under headless wgpu. Thousands of later stress runs
under load (`tools/stress-widgets.sh`) have not reproduced it. A per-test
watchdog (configurable with `LUMINATE_TEST_TIMEOUT_SECS`) stays armed to
capture per-thread CPU times and redraw counts if it recurs.
