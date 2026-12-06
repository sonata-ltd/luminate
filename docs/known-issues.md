# Known issues and design boundaries

This document records genuine remaining open items and intentional design
boundaries in Luminate. Resolved historical defects are tracked in
`CHANGELOG.md`.

## Design boundaries

### Content changes a `Layer` cannot detect automatically

A `Layer` re-records its texture automatically when its cache is invalidated,
when its layout size, scale factor, or supersample factor changes, when its
content reacts to an event (`auto_invalidate(true)`), or when its content's
widget tree changes shape above nested layers. Because iced assigns a single
stateless tag to all stateless widgets, replacing a stateless widget with
another having the same child count — or changing paint without an event
(such as a subscription-driven colour change or a paint-tier `Motion` track
inside a cached subtree) — is invisible to `Layer`. Call
`TextureCache::invalidate` (or `invalidate_region`) for such updates, or bind
the animation on the `Layer` itself.

### Settling frames (`iced_animate::settle`) and iced 0.14 observation limits

Widgets whose resting appearance differs from their moving appearance (such as
`widget::Shape` or `Layer` after a discrete move) request one settling frame
via `settle::ask`. Requests are served by a single outermost `settle::root`
(or top-level `Host`) wrapping the complete view (`iced_luminate::application`
and `iced_luminate::daemon` install this automatically):

- **Root required:** an application started from `iced::application` without
  `settle::root` or a top-level `Host` draws no settling frames (the first
  unserved ask logs a warning and under-settles rather than looping).
- **Unobserved iced 0.14 redraws:** redraws that `iced_winit` 0.14 triggers
  without informing the widget interface — `RedrawAll`, surface
  `Outdated`/`Lost` reconfiguration, `WindowEvent::ThemeChanged`, and widgets
  placed outside the view root (such as `iced_devtools`) — cannot be observed
  by the settling root.
- **Per-window scale fallback:** `iced_texture_cache`'s renderers report their
  own window's adopted scale via `DeviceGrid`. Stock iced renderers without
  per-window scale queries fall back to `iced_animate::scale_factor`, which is
  process-wide rather than per-window.

### Far-grid and extreme-coordinate limits

- **Tiled layer grids:** a tiled `Layer` addresses a window of up to 2²⁴
  texels per side around the visible region (avoiding `f32` integer precision
  loss). Within 2²² texels of a logical target's origin, windowed recordings
  share one device grid (`record_in_grid`); past 2²² texels, windows fall back
  to recording from their own corner because `f32` pixel centres lose
  half-texel precision past 2²³.
- **Far gradients:** gradients remain exact to the `f64` reference within
  2⁴⁰ device pixels (~1.1 × 10¹² px). Beyond 2⁴⁰ up to `f32::MAX`, repeat
  phase and sub-stop placement are unspecified, while drawing stays
  panic-free, repeatable, and bounded to valid gradient colours.
- **Collapsed transforms:** a transform whose determinant falls below `1e-8`
  (such as uniform scale below `1e-4` or a 90° skew) is treated as singular:
  it draws nothing and disables hit-testing, matching CSS.

### Cross-backend colour spaces

When `iced`'s `web-colors` feature is disabled (recommended), `wgpu` blends in
linear light (`CACHE_FORMAT = Rgba8UnormSrgb`) while stock `iced_tiny_skia`
blends in sRGB-encoded bytes; translucent colours therefore differ between
backends by design. If another crate enables `iced/web-colors` via Cargo
feature unification, `iced_texture_cache` automatically switches `CACHE_FORMAT`
to `Rgba8Unorm` and emits sRGB-encoded gradients to match `iced_wgpu`. CSS
filters on both backends evaluate in Filter Effects' premultiplied
encoded-sRGB working space (converted analytically on wgpu's `Rgba16Float`
load/store boundary).

### Backdrops, frosted glass, and feedback

- **No arbitrary framebuffer capture:** iced gives widgets no access to the
  window framebuffer, so `frosted` and `Backdrop::of` read source-owned
  immutable frame-boundary snapshots of textures recorded by
  `iced_texture_cache`. Before a source completes its first frame, readers
  draw a transparent backdrop.
- **Snapshot closure and movement:** removing a source closes its snapshot at
  frame `N + 1` (if no layer draws in a later frame of that window, cleanup
  waits until one does or the renderer drops). Glass inside a member layer
  whose external source moves without redrawing the member updates at the next
  frame boundary.
- **Feedback settling:** a named read whose source encloses the pane observes
  a deliberate one-frame delay and requests frames until consecutive snapshots
  compare identical with unchanged structured inputs. Oscillating feedback
  continues running; an unannounced pixel change arriving on the exact
  stopping frame without an invalidation or event is picked up on the next
  redraw.

### Stacking, culling, overlays, and platform support

- **Overflowing members:** stock `iced::widget::Stack` opens clipping layers
  over its viewport and cuts overflowing member layers. Use
  `iced_texture_cache::Stack` (`stack!`, re-exported as
  `iced_luminate::widget::stack`) when nested layers must overflow.
- **Opt-in culled discovery:** `Layer::culled_discovery(true)` works natively
  with stock `iced::widget::*` and third-party containers via standard
  `Widget::operate`. Custom widgets that shift children during `draw` without
  announcing `Operation::scrollable` trigger an automatic fallback to a full
  traversal.
- **Overlays:** native overlays (such as `pick_list` menus) open at their
  owning widget's projected layout position in window coordinates; the popup
  itself is not rotated or skewed.
- **Software backend limits:** `tiny-skia` 3D context rasters are not cached
  between frames, and `Layer::genie` degrades on the software backend to a
  scale towards the anchor corner.
- **Platform support:** native platforms only (Linux, macOS, Windows);
  WebAssembly (`wasm32`) is not supported.

## Open investigations

### Unreproduced wgpu simulator hang in `luminate/tests/widgets.rs`

Observed once under heavy machine contention: two sidebar collapse tests
(`a_vertical_sidebar_collapses_its_width_and_keeps_children_below_the_header`
and
`a_horizontal_sidebar_collapses_its_height_and_keeps_children_right_of_the_header`)
spun for over 11 minutes under headless `wgpu`. Thousands of subsequent stress
runs under load (`tools/stress-widgets.sh`) have not reproduced the hang. A
per-test watchdog (`luminate/tests/watchdog/mod.rs`, configurable via
`LUMINATE_TEST_TIMEOUT_SECS`) remains armed to capture per-thread CPU times
and redraw counts if it ever recurs.
