# Shadows

CSS `box-shadow`, CSS `text-shadow`, and host-declared `Layer::ink_overflow` on
both the wgpu and tiny-skia backends, with backend-free types and animation in
`iced_animate::shadow`.

## Current architecture

- **`animate/src/shadow/`:** the authored values, public as
  `iced_animate::shadow`:
  - `mod.rs`: `BoxShadow`, `BoxShadowList`, `TextShadow`, `TextShadowList`,
    `BLUR_OUTSET_SIGMAS` (`3.5`), `spread_radii`, directional ink outset,
    bitwise program identity (`exact_eq`, `hash_exact`), `Interpolate`,
    `Target`, and `Playable` (so `Motion::to`, `Motion::to_with` with
    `ColorAnimation`, `Motion::transition`, `Motion::play`, `Motion::enter`,
    `Motion::retire`, `Motion::animate`, and `Anim::driven` all work out of the
    box). Every constructor and builder eagerly sanitises non-finite numbers and
    negative blur radii.
  - `eval.rs` (`#[doc(hidden)]`, exposed via `iced_animate::__internal::shadow`):
    closed-form rounded-rectangle box-shadow evaluator (`erf_approx`,
    `spread_shape`, `rounded_rect_shadow`, `box_shadow_alpha`) shared by
    `iced_texture_cache`'s software rasteriser and mirrored operation for
    operation by the WGSL shader.
- **`texture_cache/src/shadow/` and `texture_cache/src/shader/shadow.wgsl`:**
  the analytic box-shadow renderer on both backends:
  - `mod.rs`: `ShadowPaint`, `ShadowMode::{Outer, Inset}`, `Device` placement in
    `f64` (measured relative to 1024-pixel cells so far-translated layers keep
    full `f32` precision), `ShadowCache` retained raster storage, and
    `shade_rect` (parallelised with `rayon` for large rasters).
  - `gpu.rs` + `shader/shadow.wgsl`: one static WGSL pipeline (`vs_main` +
    `fs_main`) drawing directly inside `iced_wgpu`'s active render pass with
    hardware `PREMULTIPLIED_ALPHA_BLENDING`, dynamic uniform parameters, a
    growable/shrinkable per-frame storage buffer for arbitrary-length shadow
    lists (no hard shadow-count cap), and target-aware blue-noise dithering.
  - `software.rs`: tiny-skia strip rasteriser caching its strip images on
    `ShadowCache` (reused across idle frames, drawn 1:1 with nearest sampling).
- **`texture_cache/src/effect/` (`chain.rs`, `run.rs`, `run/stream.rs`, `gpu.rs`):**
  `Pass::TextShadows(Vec<ShadowPass>)` in the shared filter executor. A single
  text shadow lowers directly to `Pass::Shadow` (identical to
  `Filter::DropShadow` with `σ = blur_radius / 2`). Two or more text shadows
  lower to `Pass::TextShadows`: every shadow blurs the pass's original input
  alpha independently (never the output of an earlier shadow) and composites
  beneath the preceding ones in CSS front-to-back order (`T over (S₀ over
  (S₁ over …))`).
- **`texture_cache/src/node/` and `texture_cache/src/cached.rs`:**
  `Layer::box_shadow`, `Layer::text_shadow`, and `Layer::ink_overflow`, hybrid
  direct/surface scene compositing, `VisualEffects::ink_outset`, culling,
  damage, and pointer hit-testing.

## Semantics baseline

Drafts pinned against the W3C CSS specifications:

| Spec | Used for |
|---|---|
| CSS Backgrounds and Borders 3 §7.1 / §7.1.1 | `box-shadow` syntax, blur radius `r = 2σ`, spread-radius cubic ratio rule, outer border-box knockout, inset clipping, front-to-back paint order |
| CSS Text Decoration 3 §4 | `text-shadow` blur radius `r = 2σ`, independent multi-shadow evaluation, front-to-back paint order |
| Web Animations 1 | Shadow-list interpolation (padding the shorter list with transparent zero shadows; inset vs outer switching discretely at 0.5) |
| CSS Color 4 | Colour interpolation in structured shadow-list animations (`ColorAnimation`) |
| CSS Transforms 2 §7.1 & Filter Effects 2 §3 | Shadows are decorative: they do not establish a backdrop root, do not flatten `preserve-3d`, and do not capture pointer hits |

Readings (INTERP), extensions (EXT) and departures (DEPART):

| Kind | What |
|---|---|
| INTERP | Blur is specified as CSS blur radius `r` (`with_blur_radius(r)`), whose Gaussian standard deviation is `σ = r / 2` (`sigma()`). By contrast, `DropShadow::with_blur` and `Frosted::radius` continue to take `σ`. |
| INTERP | Outer shadows are knocked out under the rounded border box (`1 − coverage(border box)`) so they never bleed through a translucent layer; inset shadows are clipped to the rounded border box (`coverage(border box)`). |
| INTERP | Spread follows CSS Backgrounds 3 §7.1.1: with `d = if inset { -spread } else { spread }`, positive `d` leaves sharp corners (`r = 0`) sharp, grows small radii (`0 < r < d`) by `r + d · (1 + (r / d − 1)³)`, and grows `r ≥ d` linearly to `r + d`; negative `d` shrinks linearly floored at `0`. Adjusted radii are normalised against the spread box's dimensions. A collapsed outer spread paints nothing; a collapsed inset cutout fills the entire border box solidly. |
| INTERP | Shadows paint front-to-back in list order (the first entry on top), matching CSS. |
| INTERP | Shadows do not establish a backdrop root, do not flatten `TransformStyle::Preserve3d`, and do not enlarge pointer hit-test bounds. |
| DEPART | No `currentcolor`: every shadow carries an explicit `Color`. |
| EXT | `Layer::ink_overflow(Padding)` lets a host declare custom paint overflow outside the layer's layout box without introducing a widget-to-layer protocol. |

## Box shadow: closed-form rounded-rectangle evaluator

The shadow of a rounded rectangle is its area coverage convolved with a 2D
Gaussian of standard deviation `σ = blur_radius / 2`.

- **Exact `erf` & pixel-box-averaged `cdf_edge`.** `erf_approx` uses
  Abramowitz & Stegun 7.1.26 (max error `1.5 × 10⁻⁷`, odd-symmetric, saturated
  at `|x| ≥ 6`). For `σ < 4.0` device pixels, `cdf_edge` evaluates the exact
  pixel-box-averaged antiderivative
  `∫_{a − 0.5}^{a + 0.5} ½ erf(u / (σ√2)) du` using
  `F(u) = u · erf(u) + exp(−u²) / √π`, which converges smoothly to exact 1D
  pixel coverage as `σ → 0⁺` even on fractional pixel edges. Above `σ = 4.0`,
  point-sampled `½ erf(a / (σ√2))` agrees within `0.16 / 255` and avoids
  catastrophic cancellation for arbitrarily large `σ`. For `σ ≤ 10⁻⁴`, the
  evaluator falls back directly to analytic elliptical rounded-rectangle
  coverage (`geometry::coverage`).
- **Separable straight body + 20-bin `s = √(dy)` corner quadrature.**
  Square rectangles evaluate in closed form as
  `cdf_interval(p.x, l, r, σ) · cdf_interval(p.y, t, b, σ)`. Rounded and
  elliptical rectangles split vertically into up to three bands:
  1. The straight middle band `[top_end, bot_start]`, evaluated analytically as
     the separable product of horizontal and vertical `cdf_interval`s;
  2. The top curved band `[t, top_end]` clipped to `[p.y − reach, p.y + reach]`
     (where `reach = 0.5 + 3.5σ`), integrated across `CORNER_BAND_SAMPLES = 20`
     bins spaced uniformly in `s = √(y − t)` with exact telescoping Gaussian bin
     weights `cdf_edge(p.y − v_k, σ) − cdf_edge(p.y − v_{k+1}, σ)` and
     midpoints in `s` (`y_mid = t + s_mid²`), removing the `√(y − t)` tangent
     singularity at `y = t`;
  3. The bottom curved band `[bot_start, b]`, evaluated in `s = √(b − y)` as the
     exact vertical mirror of the top band so reflection symmetry holds to float
     precision.
  All four elliptical corners are queried independently in `row_x_bounds`, so
  asymmetric opposite corners whose vertical radii overlap (`y_top > y_bot`) are
  partitioned cleanly at their midpoint.
- **Accuracy.** Across sharp, rounded, circular, elliptical, asymmetric
  overlapping, positive/negative spread, collapsed, and inset shapes over
  `σ ∈ [0, 16]`, the closed form agrees with a brute-force supersampled `f64`
  2D Gaussian convolution to within `1.0 / 255` level on CPU arithmetic and
  within `GPU_VS_REFERENCE` (`≤ 2` levels) after 8-bit dithered compositing on
  both `tiny-skia` and `wgpu`.
- **Blur outset.** `BLUR_OUTSET_SIGMAS = 3.5` (`3.5σ = 1.75 · blur_radius`),
  matching `Accuracy::Standard`'s Gaussian tail truncation (`< 0.06 / 255`).

## Colour spaces (`GAMMA_CORRECTION` and `iced/web-colors`)

- On **`wgpu`** with default gamma-correct linear rendering
  (`iced_graphics::color::GAMMA_CORRECTION == true`, sRGB targets), shadow
  colours are decoded from sRGB to linear light before packing into
  `ShadowTerm`, accumulated in linear light, and dithered in the sRGB-encoded
  storage domain before hardware `PREMULTIPLIED_ALPHA_BLENDING` (matching
  `shader/gradient.wgsl` and `iced_wgpu`).
- Under **`iced/web-colors`** (`GAMMA_CORRECTION == false`, `Rgba8Unorm`
  targets) and on **`tiny-skia`**, shadow colours remain in encoded sRGB and
  dither directly at 8-bit unorm steps.
- **`text_shadow`** runs in the shared filter executor's premultiplied sRGB
  working space on both backends (identical to `Filter::DropShadow`), converting
  analytically across the cache-texture boundary on load and store.

## Hybrid direct and surface compositing

`texture_cache/src/node/render.rs` selects between two paths for `box_shadow`:

1. **Direct render-pass path (fast path).** When a flat layer has `box_shadow`,
   no `backdrop_filter`, no grouped members, `opacity == 1`, identity `filter`,
   no `text_shadow`, no live `warp`, no morph `crop`, is not `Strategy::Tiled`,
   and its 2D transform is a pure translation/scale expressible as an iced
   `Transformation`:
   - Outer shadows draw directly behind the layer's own plane in iced's render
     pass (`ShadowMode::Outer`);
   - The layer's cached own plane draws as usual;
   - Inset shadows draw directly on top (`ShadowMode::Inset`).
   No extra intermediate surface is allocated and animating `box_shadow` never
   re-records `own_cache`.
2. **Surface path (general path).** Whenever `box_shadow` combines with 2D
   rotation/skew/3D transforms, `opacity < 1`, `filter`, `backdrop_filter`,
   `text_shadow`, `Preserve3d`, grouped members, or `Strategy::Tiled`,
   `draw_surface_layers` (or `draw_window` for tiled/filtered paths) paints in
   local untransformed space:
   1. Outer box shadows (`ShadowMode::Outer`), unclipped by `border_radius`;
   2. Layer content (rounded by `border_radius` inside the surface when outer
      shadows are present so outer shadows outside the corners stay intact),
      with `text_shadow` applied exclusively to the content alpha before outer
      or inset box shadows are merged;
   3. Inset box shadows (`ShadowMode::Inset`).
   The assembled surface then passes through any layer `filter`, `opacity`,
   2D/3D transform, or `Preserve3d` context ordering (with 3D children remaining
   independent planes because `box_shadow` does not set `flattens_3d`).

## `Pass::TextShadows`

In `texture_cache/src/effect/`:
- A single visible `TextShadow` lowers to `Pass::Shadow` (the same pass as
  `Filter::DropShadow` with `σ = blur_radius / 2.0`), giving bit-identical
  output on both backends.
- Two or more visible `TextShadow`s lower to `Pass::TextShadows(Vec<ShadowPass>)`.
  On both the CPU executor (`run.rs`, including the streaming executor in
  `run/stream.rs`) and the GPU executor (`gpu.rs` + `shader/effect.wgsl`), every
  entry reads the pass's original input alpha independently, blurs and shifts
  it, and composites in reverse list order beneath the original content
  (`T over (S₀ over (S₁ over …))`).
- When a layer has both `text_shadow` and `filter` (without `box_shadow` or
  `backdrop_filter`), `text_shadow` fuses ahead of `filter` into one `Plan`.
  When combined with `box_shadow` or `backdrop_filter`, `prepare_surface_text_shadow`
  runs `text_shadow` on the content texture alone (cached by stamp on
  `node.shadow_state.text_shadowed`) before combining with the box shadows, so
  `text_shadow` never shadows the box shadow.

## Ink overflow, culling, damage and hit-testing

`VisualEffects::ink_outset` (`texture_cache/src/node/picture.rs`) returns the
per-side union of:
- Host-declared `Layer::ink_overflow(Padding)` (sanitised to finite
  non-negative logical pixels);
- Every visible outer `BoxShadow` (`3.5σ + 1 + spread ± offset` per side);
- Every visible `TextShadow` (`3.5σ + 1 ± offset` per side).

This single outset feeds:
- **Layer extent and culling (`Layer::culled_discovery`)**: an offscreen layer
  whose outer `box_shadow`, `text_shadow`, or `ink_overflow` reaches into the
  viewport stays alive and paints into view, and is culled once the outset
  leaves the viewport;
- **Damage**: animating `box_shadow` or `text_shadow` runs at `Tier::Composite`,
  never re-records `own_cache`, and reports the union of the previous and
  current outset footprints to both retained snapshots and incremental software
  present (`SoftwarePresent`);
- **Recorded texture padding (`ink_overflow` only)**: host-declared
  `ink_overflow` expands both the cached texture's bleed margin and the
  `live_at_rest` clip without moving the layout content box;
- **Hit-testing**: pointer hit-testing always tests against the layer's
  `content_bounds` (and `border_radius` corners), never against `ink_outset`, so
  outer box shadows and text shadows never intercept clicks.
