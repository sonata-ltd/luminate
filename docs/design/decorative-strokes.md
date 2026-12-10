# Decorative Strokes

CSS decorative strokes (`solid`, `double`, `dotted`, `dashed`, and $G^2$ `wavy`
lines) and pure-Rust path dashing on both the `wgpu` and `tiny-skia` backends,
with backend-free geometry, animation, and analytic SDF evaluation in
`iced_animate::decoration` and `iced_animate::path`.

## Current architecture

- **`animate/src/path/dash.rs`:** backend-free cubic Bézier stroke dashing
  (`DashPattern`, `PathData::dashed`, and `Path::line_dash` /
  `Path::dash_offset` on the `geometry` path widget). Slices cubic subpaths
  analytically in `f64` arc-length space without calling
  `iced_graphics::geometry::Stroke::line_dash`.
- **`animate/src/decoration/`:** the authored values, $G^2$ wavy path
  generator, and shared analytic SDF evaluator, public as
  `iced_animate::decoration` (and re-exported from `iced_texture_cache` and
  `iced_luminate::widget::compositing`):
  - `mod.rs`: `StrokeCap::{Butt, Round, Square}`, `Wave` (`Animatable` as three
    scalars: `wavelength`, `amplitude`, `phase`), `DecorationStyle::{Solid,
    Double, Dotted, Dashed, Wavy}`, `DecorationLine` (`Interpolate`, `Target`
    with `ColorAnimation`, `Playable`, `to_path`, `ink_bounds`,
    `perpendicular_extent`, bitwise `exact_eq` / `hash_exact`), `PathData::wavy`,
    and optional `geometry::Frame` drawing helpers (`DecorationLine::draw`,
    `PathData::to_geometry`, `PathData::stroke_into`).
  - `eval.rs` (`#[doc(hidden)]`, exposed via `iced_animate::__internal::decoration`):
    device-space analytic SDF evaluator (`DeviceStroke`, `device_bounds_f64`,
    `prepare_device_stroke`, `coverage`, `MAX_GPU_DASH_SEGMENTS = 16`) shared by
    `iced_texture_cache`'s software rasteriser and mirrored operation for
    operation by `shader/decoration.wgsl`.
- **`animate/src/decoration_widget.rs` (`geometry` feature):** standalone
  `iced_animate::widget::Decoration` (`decoration(..)`) widget rendering an
  animated `DecorationLine` through `iced_graphics::geometry` with `Tier::Paint`
  geometry caching.
- **`texture_cache/src/decoration/` and
  `texture_cache/src/shader/decoration.wgsl`:** analytic device-space renderer
  on both backends:
  - `mod.rs`: `DecorationPaint`, `DecorationCache`, `DecorationRenderer`
    (separate trait from `TextureRenderer` so third-party renderers delegate
    only what they support), `DecorationLayer` (`decoration(..)`), `Device`
    placement in `f64` (`device_f64`), and `rayon`-parallelised `shade_rect`
    measured per 256-pixel cell.
  - `gpu.rs` + `shader/decoration.wgsl`: one static WGSL pipeline (`vs_main` +
    `fs_main`) drawing directly inside `iced_wgpu`'s active render pass with
    hardware `PREMULTIPLIED_ALPHA_BLENDING` and a single 176-byte dynamic
    uniform buffer (zero storage buffers, zero textures — compatible with
    WebGL2 / GLES 3.0 downlevel limits). Overflow dash patterns exceeding 16
    even-expanded segments fall back transparently to cached CPU-rasterised
    strip textures (`gpu_ext_dash_tiles`).
  - `software.rs`: tiny-skia strip rasteriser caching its strip images on
    `DecorationCache` (reused across idle frames, drawn 1:1 with nearest
    sampling).
- **`texture_cache/src/display_list.rs` & `texture_cache/src/renderer/`:**
  `Command::Decoration(DecorationPaint, DecorationCache)` makes every
  decoration fully captureable and replayable in `DisplayList`s
  (`live_at_rest`), preserves open `Isolation::Isolate` scopes via
  `draw_decoration_isolated`, and submits primitives/strips in root logical
  space to eliminate far-coordinate `f32` precision collapse.

## Semantics baseline

Drafts pinned against the W3C CSS, SVG, and WHATWG specifications:

| Spec | Used for |
|---|---|
| CSS Text Decoration 3 §2.2 / Level 4 §2.2 & §2.5 | `text-decoration-style` (`solid`, `double`, `dotted`, `dashed`, `wavy`) and `text-decoration-thickness`; default proportions (`double` gap `T`, `dotted` gap `T`, `dashed` `[3T, 2T]`, `wavy` wavelength `max(6T, 4)` and amplitude `max(1.5T, 1)`) |
| SVG 2 §13.5 & Canvas 2D `setLineDash` | `stroke-dasharray` / `stroke-dashoffset`: alternating on/off lengths, odd-length pattern doubling (`[a]` behaves as `[a, a]`), positive offset shifting backward along the path, negative and large offsets wrapping cleanly modulo period, `[0, gap]` zero-length dots with round/square caps, closed-loop seam merging |
| Web Animations 1 | Repeatable-list interpolation for `DashPattern` (expanding to `lcm(a, b)` up to 64 segments; `solid ↔ dashed` switching discretely at `t = 0.5`), discrete switching of mismatched `DecorationStyle` variants at `t = 0.5`, continuous interpolation of matching styles (`Double` gap, `Dotted` gap/offset, `Dashed` pattern/offset, `Wavy` `Wave`) |
| CSS Color 4 | Colour interpolation in structured `DecorationLine` animations (`ColorAnimation`) |

Readings (INTERP), extensions (EXT) and departures (DEPART):

| Kind | What |
|---|---|
| INTERP | Odd-length dash arrays double before period calculation and evaluation (`[a, b, c]` → `[a, b, c, a, b, c]`). Empty or all-zero patterns collapse to solid. |
| INTERP | `Dotted` with `StrokeCap::Butt` renders zero-length butt dashes (invisible), matching SVG/Canvas 2D. `DecorationLine::dotted` defaults to `StrokeCap::Round`; explicit `.with_cap(StrokeCap::Square)` produces square dots. |
| INTERP | `Dotted` defaults to `clip_ends = false`, aligning dots flush inside `[start + T/2, end - T/2]` so dots never overhang text run edges; `clip_ends = true` switches to a continuous periodic lattice clipped flush at `[start, end]` for scrolling or multi-span alignment. |
| INTERP | `DecorationLayer` binds its `DecorationLine` and `opacity` at `Tier::Paint` and selectively invalidates only its own ink footprint inside any enclosing `Layer` on animation and on `Drop`. |
| DEPART | No `currentcolor` or `text-decoration-skip-ink` glyph cutout: every `DecorationLine` carries an explicit `Color`, and a host such as `iced-css` splits runs around descenders before emitting `DecorationPaint`s. |
| EXT | `Wave` (`wavelength`, `amplitude`, `phase`), explicit `StrokeCap`, `clip_ends`, scrolling `offset` / `phase`, arbitrary orientation `(start → end)`, and `DecorationPaint::with_visible` viewport culling. |

## Why `iced_animate` bypasses `Stroke::line_dash`

Both `Path::line_dash` and `DecorationLine::to_path` slice cubic Béziers in
pure Rust (`animate/src/path/dash.rs`) instead of forwarding a pattern to
`iced_graphics::geometry::Stroke::line_dash`. Direct inspection of iced 0.14's
renderer crates revealed fundamental cross-backend incompatibilities in stock
`Stroke::line_dash`:

1. **`LineDash::offset` is a `usize`, not `f32`:** fractional and negative
   dash offsets (required for smooth marching-ants animations and CSS/SVG
   `stroke-dashoffset`) cannot even be represented.
2. **`iced_wgpu 0.14.0` (`src/geometry.rs`, `dashed()`):**
   - Passes `line_dash.offset` as `RepeatedPattern { index: line_dash.offset, .. }`,
     treating `offset` as a **segment array index** rather than a pixel
     distance.
   - Walks the flattened path with `lyon::algorithms::walk::walk_along_path`
     and emits a single straight `line_to` between dash start and end points,
     **collapsing curved dashes into straight chords** across bends.
   - Drops trailing partial dashes before the end of a subpath because the
     walker callback only fires at full interval boundaries, does not merge
     closed-loop seams, and mishandles zero-length `[0.0, gap]` dot dashes.
3. **`iced_tiny_skia 0.14.1` (`src/geometry.rs`):**
   - Passes `line_dash.segments` directly into `tiny_skia::StrokeDash::new`
     **without doubling odd-length arrays**; `tiny_skia::StrokeDash::new`
     returns `None` for any odd-length slice, silently turning patterns such as
     `[6.0]` into solid strokes.
   - Casts `line_dash.offset as f32` and treats it as a **pixel distance** —
     directly contradicting `iced_wgpu`'s segment-index semantics.

Pure-Rust arc-length slicing in `animate/src/path/dash.rs` eliminates every
one of these bugs: odd-length patterns double per SVG/Canvas 2D, curved dashes
stay exact cubic Béziers via de Casteljau subdivision, `[0.0, gap]` emits
zero-length dot subpaths, closed loops merge dashes across the closing seam
without extra caps or double-blended alpha, and both `wgpu` and `tiny-skia`
receive identical geometry.

## $G^2$ curvature-matched quarter-wave cubic Bézier

`PathData::wavy` represents each quarter wavelength of
$y(x) = \sin(\tfrac{\pi}{2} x)$ on $x \in [0, 1]$ with a single cubic Bézier
$B(t) = (x(t), y(t))$, $t \in [0, 1]$, giving four cubics per full wavelength.
The endpoints and horizontal crest tangent fix:

$$P_0 = (0, 0), \qquad P_1 = (C_1, Y_1), \qquad P_2 = (X_2, 1), \qquad P_3 = (1, 1).$$

Enforcing the exact sine derivatives and curvatures at both ends determines
all three constants in closed form:

1. **Zero-crossing slope ($t = 0$):**
   $\frac{dy}{dx}\big|_{t=0} = \frac{Y_1}{C_1} = \frac{\pi}{2} \implies C_1 = \frac{2}{\pi} Y_1$.
2. **Inflection curvature ($t = 0$):**
   $\kappa(0) = 0 \iff (P_1 - P_0) \times (P_2 - P_1) = 0$. Substituting
   $P_0 = (0, 0)$, $P_1 = (\tfrac{2}{\pi} Y_1, Y_1)$, $P_2 = (X_2, 1)$ gives
   $\tfrac{2}{\pi} Y_1 - X_2 Y_1 = 0$, hence:

   $$X_2 = \frac{2}{\pi} \approx 0.6366197723675814.$$

3. **Crest curvature ($t = 1$):**
   For a cubic whose $P_2$ and $P_3$ share $y = 1$,
   $x'(1) = 3(1 - X_2)$, $y'(1) = 0$, and $y''(1) = 6(Y_1 - 1)$, so
   $\kappa(1) = \frac{y''(1)}{x'(1)^2} = \frac{2(Y_1 - 1)}{3(1 - X_2)^2}$.
   Matching the sine crest curvature $\kappa_{\sin}(1) = -\frac{\pi^2}{4}$ with
   $1 - X_2 = \frac{\pi - 2}{\pi}$ yields:

   $$Y_1 = 1 - \frac{3(\pi - 2)^2}{8} \approx 0.5110996846858268, \qquad C_1 = X_2 \cdot Y_1 \approx 0.3253761580802305.$$

Properties of this construction:
- Every quarter join is $G^2$-continuous (matching position, unit tangent, and
  signed curvature at every zero crossing and crest/trough).
- Maximum vertical deviation from exact $\sin(\tfrac{\pi}{2} x)$ across the
  entire quarter wave is **$< 0.00059 \cdot A$ (`< 0.06%`)**.
- Partial leading waves (from arbitrary `Wave::phase`) and partial trailing
  waves (at arbitrary segment `length`) are trimmed cleanly to exact $s = 0$
  and $s = L$ by solving strictly monotone $x(t) = x_{\text{target}}$ with 4
  iterations of `f64` Newton–Raphson and splitting via `f64` de Casteljau
  subdivision.

## Analytic device-space SDF evaluator

`iced_texture_cache` evaluates every `DecorationPaint` directly per device
pixel using one shared analytic model (`animate/src/decoration/eval.rs` on CPU
and `texture_cache/src/shader/decoration.wgsl` on `wgpu`):

- **`f64` `ref_px` rebasing and root-space submission:**
  `prepare_device_stroke` projects `start` and `end` into device pixels in
  `f64`, drops a perpendicular from a local reference pixel `ref_px` (cell
  centre on CPU, midpoint of the clipped quad on GPU) onto the infinite
  centreline, and folds all periodic offsets (`Dotted` pitch, `Dashed` period,
  `Wavy` phase in $[0, 2\pi)$) in `f64` before casting local relative
  coordinates to `f32`. Both renderer backends compute `(scale64, offset64)`
  in `f64` (`device_map_f64`) and submit primitives/strips in small root
  logical coordinates via `with_transformation(transformation.inverse(), ..)`
  so far scrolled strokes (tested at `33_554_436.0` logical px at `scale = 1.5`,
  where `f32` has ULP = 4 device pixels) exhibit zero positional or phase
  collapse. On `tiny-skia`, strip origins are nudged by at most 1 ULP so
  `iced_tiny_skia`'s `(bounds.x / width_scale) as i32` truncation never shifts
  a strip by 1 pixel at non-power-of-two scales such as `1.5×`.
- **Energy-conserving sub-pixel hairlines (`stroke_coverage`):**
  Instead of `clamp(0.5 + half_t - dist, 0, 1)` (which over-brightens strokes
  thinner than 1 device pixel), coverage integrates the 1-pixel box filter
  analytically across $[-h, +h]$:

  $$\text{cov}(d, h) = \operatorname{clamp}\!\bigl(\min(d + \tfrac{1}{2}, h) - \max(d - \tfrac{1}{2}, -h),\; 0,\; 1\bigr).$$

  For any thickness $T = 2h < 1$ device pixel, peak coverage equals $T$ and
  the perpendicular cross-section integral $\sum_y \text{cov}(y)$ equals $T$
  (exact energy conservation).
- **Safeguarded Newton–Raphson wavy SDF:**
  Within the bounded search window $[x - r, x + r]$ where
  $r = \min(h + 0.75, \lambda / 2)$, `wavy_closest` launches `WAVY_SEEDS = 9`
  evenly spaced seeds and runs `WAVY_NEWTON_ITERS = 3` iterations of
  safeguarded Newton–Raphson on $g(t) = (t - x)^2 + (A\sin(\omega t + \phi) - y)^2$.
  Whenever the second derivative $g''(t) \le 10^{-4}$ (non-convex region
  inside a steep crest/trough where $A\omega^2 > 1$) or a Newton step fails to
  decrease $g(t)$, the solver falls back to a strictly positive-definite
  Gauss–Newton step $g'(t) / (1 + (A\omega\cos\theta)^2)$ clamped to
  $\pm\lambda/4$. This converges smoothly even at $A / \lambda \ge 1$
  ($A\omega^2 \approx 5$).
- **Exact tangent/normal wavy caps:**
  When `!clip_ends`, `Round` caps follow naturally from the Euclidean distance
  to the clamped interval $[x_{\text{lo}}, x_{\text{hi}}]$. For `Butt` and
  `Square` caps on `Wavy`, the endpoint's exact tangent
  $\hat{t} = (1, A\omega\cos\theta) / \sqrt{1 + (A\omega\cos\theta)^2}$ and
  normal $\hat{n}$ define the half-plane cut and perpendicular thickness; both
  `device_bounds_f64` and `DecorationLine::ink_bounds` reserve axial reach
  `half_t` for sloped wavy `Butt` caps and `half_t * √2` for wavy `Square`
  caps so tilted cap corners are never clipped by the tight quad.
- **176-byte WebGL2-safe UBO and `ext_dash` fallback:**
  `Params` in `gpu.rs` and `decoration.wgsl` is exactly 176 bytes (`11 × vec4`,
  verified by a compile-time `assert!` and `naga` layout validation under
  `Capabilities::empty()`), packing up to `MAX_GPU_DASH_SEGMENTS = 16`
  even-expanded dash lengths inline with zero storage buffers and zero
  textures. Dash arrays whose even-expanded length exceeds 16 (such as a
  20-segment pattern or an 11-segment odd pattern doubled to 22) route through
  `draw_decoration_ext_dash`, which rasterises tiles on the CPU in
  `WGPU_TRANSFER_ENCODING`, uploads them once into the renderer's texture
  store, and caches them on `DecorationCache` across idle frames.
- **`DisplayList`, `in_isolation`, and colour spaces:**
  - `draw_decoration` records `Command::Decoration(paint, cache)` whenever
    `TextureRenderer::capture` is active, so `Layer::live_at_rest(true)`
    remains fully replayable.
  - Inside an open `Isolation::Isolate` scope (`in_isolation() == true`), both
    backends render into a private offscreen grid texture via `record_in_grid`
    and enqueue it into the active run so `draw_decoration` never flushes the
    isolation scope.
  - On `wgpu`, `stroke_color` decodes RGB to linear light when
    `iced_graphics::color::GAMMA_CORRECTION` is `true` (`Rgba8UnormSrgb`
    targets) and passes encoded sRGB directly under `iced/web-colors`
    (`Rgba8Unorm` targets).

## Tolerances

- **CPU ↔ analytic reference & GPU ↔ analytic reference:**
  - Solid strokes and sub-pixel hairlines (`thickness = 0.5`, `0.25`): within
    `ROUNDING` (`<= 1 / 255` per channel) on `tiny-skia`, default linear
    `wgpu`, and `iced_wgpu/web-colors`.
  - All 5 styles (`Solid`, `Double`, `Dotted`, `Dashed`, `Wavy`), all 3 caps
    (`Butt`, `Round`, `Square`), horizontal/vertical/diagonal orientations,
    scales `1.0` / `1.5` / `2.0`, steep waves (`A / λ = 1.0`), `clip_ends`,
    `ext_dash` (>16 segments), and far scrolled coordinates (`33_554_436.0` at
    `1.5×`): within `GPU_VS_REFERENCE` (`<= 2 / 255` per channel) under
    linear/sRGB round-trip and hardware blending.
- **Idle cache reuse and `DisplayList` replay:** `EXACT` (`0 / 255`, byte for
  byte) on the same backend.

## `iced-css` integration pattern

A text layout or CSS widget (such as `iced-css`) does not need to wrap every
text decoration span in a separate `DecorationLayer` widget. Instead, its
custom `Widget` bounds its renderer by `R: DecorationRenderer`, stores a
`DecorationCache` per span (or pooled per line) inside widget `State`, and
emits `DecorationPaint`s directly inside its `draw` method (under any nested
`renderer.with_layer` clips or translations):

```rust,ignore
use iced_core::{Point, Rectangle};
use iced_texture_cache::{
    DecorationCache, DecorationLine, DecorationPaint, DecorationRenderer,
};

fn draw_span_underline<R: DecorationRenderer>(
    renderer: &mut R,
    line: DecorationLine,
    start: Point,
    end: Point,
    clip: Rectangle,
    cache: &DecorationCache,
) {
    let paint = DecorationPaint::new(line, start, end).with_visible(clip);
    renderer.with_layer(clip, |r| {
        r.draw_decoration(&paint, cache);
    });
}
```

On `wgpu`, every standard decoration (`Solid`, `Double`, `Dotted`, `Dashed` up
to 16 segments, `Wavy`) draws directly inside iced's active render pass with
zero intermediate textures; on `tiny-skia` (and for `ext_dash` >16 segments on
`wgpu`), `cache` retains the rasterised strip across idle frames with zero
re-rasterisation.
