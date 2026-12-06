# Gradients

CSS gradients — `linear-`, `radial-` and `conic-gradient()` and their
`repeating-` forms — filling a rounded rectangle on both backends.

## Current architecture

- **`animate/src/values/`:** shared CSS value model (`Length`,
  `LengthPercentage` as an allocation-free affine `Offset` or
  `min`/`max`/`clamp` expression, resolved against an explicit reference
  length).
- **`animate/src/color.rs`, `geometry.rs`, `dither.rs`:** shared CSS Color 4
  colour spaces, interpolation, missing components, hue fix-up and Ray Trace
  gamut mapping; analytic device-pixel rounded-rectangle coverage
  (`RoundedRect`); and 64×64 void-and-cluster blue-noise triangular dithering
  and quantisation.
- **`animate/src/gradient/`:** backend-free gradient arithmetic:
  - `mod.rs`: authored value (`Gradient`, shapes, stops, hints).
  - `resolve.rs`: geometry, stop fix-up, segments, moment trees, and
    CPU-baked premultiplied piecewise-linear ramps (`BakedGeometry`,
    `BakedRamp`, `BakedSegment`).
  - `field.rs`: the parameter `t` of each shape.
  - `filter.rs`: exact footprint filter (box-filtered over pixel footprints,
    hard stops, repeat wraps, radial disks, conic sweeps).
  - `paint.rs`: pixel evaluation, coverage, dithering and quantisation.
  - `motion.rs`: structured animation (`GradientMix`, `GradientAnimation`,
    `Target` implementation for `Motion::to` / `Motion::to_with`, snapshots).
- **`texture_cache/src/gradient/`:**
  - `mod.rs`: `GradientPaint`, `GradientLayer`, `GradientCache`, `Corners`,
    `GradientRenderer`, and region invalidation.
  - `gpu.rs` + static `shader/gradient.wgsl`: a single static WGSL shader
    compiled synchronously in milliseconds (single-call-site structure so
    ANV/RADV/LLVM compile quickly, with a compile-time switch only between
    read-only storage buffer and `Rgba32Float` texture fallback for
    WebGL2/GLES). Each resolved gradient is baked on the CPU into
    premultiplied linear-sRGB (or sRGB-encoded under `iced/web-colors`)
    piecewise-linear segments and drawn as a tight quad with a 128-byte
    dynamic uniform buffer, a shared static 64×64 `R8Unorm` blue-noise
    texture, and hardware `wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING`
    directly inside `iced_wgpu`'s active render pass (`Primitive::draw`
    returns `true`).
  - `software.rs`: evaluates the shared per-pixel arithmetic into retained
    CPU image strips (up to 4 Mi pixels per strip) drawn 1:1 by
    `iced_tiny_skia`.
  - `mix.rs`: cross-fade terms (`PaintTerm`) and lazily rasterised 256×256
    half-float `SnapshotRaster` tiles bounding deep cross-fades.
- **`gradient_reference/` & `workspace_tests/`:** independent `f64` adaptive
  cubature reference; reference integration tests against `gradient_reference`
  live in `workspace_tests/`.

## Semantics baseline

The CSS editor's drafts these semantics follow (fetched 2026-11-24, pinned by
date and first 16 hex digits of the HTML SHA-256):

| Spec | Draft | sha256 |
|---|---|---|
| CSS Images 3 | ED 8 Oct 2026 | 2db61d36c5eac5d3 |
| CSS Images 4 | ED 3 Nov 2026 | 9edc0471e0602e84 |
| CSS Color 4 | ED 23 Nov 2026 | 75c9fe300638596b |
| CSS Shapes 1 | ED 16 Nov 2026 | 3e3dbe998f3bc031 |
| CSS Backgrounds 3 | ED 16 Dec 2025 | aa2be61194727348 |

Extensions (EXT), readings (INTERP) and departures (DEPART):

| # | Kind | What |
|---|---|---|
| D1 | EXT | Conic gradients interpolate `from`, centre and stops by index (§7.4 lists no conic form). |
| D2 | EXT | Two ends with different interpolation methods cross-fade. |
| D3 | EXT | Hints belong to their stop interval; an absent hint is that interval's midpoint. |
| D4 | INTERP | A "combination of length and percentage" is a position with both parts, or a list mixing px-only and %-only positions. |
| D5 | DEPART | The average colour of an unresolvable repeating gradient is the true average of the line's colour (hints and space included). It equals Images 3 §3.3's stop algorithm exactly for `in srgb` without hints. |
| D6 | INTERP | Insufficient resolution is handled by footprint filtering, which converges to the average, not by a threshold switch. At period 0 (or below 2⁻¹⁶ of the line position) the §3.3 evenly-spaced construction is used. |
| D7 | INTERP | At a position shared by several stops the colour is the last stop's (right-continuous). |
| D8 | INTERP | Hint limits: H ≤ 0 gives C = 1 for P > 0; H ≥ 1 gives C = 0 for P < 1. |
| D9 | EXT | Two-value ellipse extents: a corner keyword on an axis is √2 × that axis's side distance. |
| D10 | EXT | Dithering (CSS: "UAs may dither"). |
| D11 | EXT | Elliptical corners, and a gradient box separate from the painted shape. |
| D12 | INTERP | Footprint filtering averages in the premultiplied storage encoding (`Encoding::Linear` on wgpu by default; `Encoding::Srgb` on tiny-skia and under `iced/web-colors`). |

Note on Images 4 §3.3.2: the draft's prose example `conic-gradient(red -50%,
yellow 150%)` quotes #f50 / #fa0, whereas the normative stop rules (and
Chromium 158 / Firefox 160) give #f40 / #fb0 (one quarter and three quarters).
Luminate follows the stop rules.

## Browser comparison

Recorded browser vectors from headless Chromium 158 and Firefox 160 live in
`texture_cache/tests/data/browser_vectors.json` and are checked by
`animate/tests/browser_vectors.rs`:

- **Gamut:** both browsers clip out-of-gamut interpolated colours; Luminate
  gamut maps per CSS Color 4 §14.2 (Ray Trace).
- **Zero period:** both browsers draw a zero-period repeating gradient as its
  last stop; Luminate draws the Images 3 §3.3 average.
- **Two-value radial extents:** rejected as invalid by both browsers; D9 is a
  Luminate extension.
- **Hints:** a hint coinciding with a stop (`red, 0%, blue`) takes the H = 0
  limit in both browsers, matching D8.

## Pipeline

### Resolution & CPU baking (`animate/src/gradient/`)

Per resolved gradient, on the CPU in `f64`:

1. Resolve and fix up stop positions (CSS Images 4 §3.5.3).
2. Convert each stop into the interpolation space, keeping out-of-gamut
   values, carrying missing components forward (Color 4 §13.4), and marking
   powerless hues missing.
3. Build stop-interval segments: fill missing components, fix up hues
   (§13.6), premultiply (§13.5), and compute hint exponents.
4. Integrate each segment's decoded colour (`∫g`, `∫(u − start)g`) into a
   **moment tree** (`resolve::moment_tree`) so whole-segment runs evaluate in
   `O(log n)` without catastrophic cancellation, and subdivide nonlinear
   colour/hint intervals (`filter::split`) where the decoded colour turns
   sharply (HSL sector corners, gamut boundaries, transfer-function knees).
5. Keep stop/hint positions and repeat periods in `f64`, narrowing relative
   to a local measuring point near the drawn region (`Resolved::measured_from`
   and reference-radius offsets for distant radial rings) so distant stops or
   far gradient boxes retain precision.
6. For wgpu, bake each resolved gradient on the CPU into premultiplied
   piecewise-linear segments (`BakedRamp`, `BakedSegment`) in the renderer's
   target encoding (`Encoding::Linear` when `GAMMA_CORRECTION` is active,
   `Encoding::Srgb` when `iced/web-colors` is enabled) so `shader/gradient.wgsl`
   evaluates every colour space, gamut-mapped curve, and hint uniformly in one
   static shader without per-colour-space shader variants.

### GPU rendering (`texture_cache/src/gradient/gpu.rs`, `shader/gradient.wgsl`)

- Single static WGSL shader module compiled synchronously on pipeline
  creation (one variant for storage buffers; one `Rgba32Float` 2D texture
  fallback for WebGL2/GLES adapters without fragment storage buffers).
- Each gradient draw binds a tight device-pixel quad, a 128-byte uniform
  block (dynamic uniform offset), the segment store, a shared static 64×64
  `R8Unorm` blue-noise texture, and an optional `SnapshotRaster` texture.
- Evaluates up to `MAX_TERMS` (8) cross-fade terms in one pass, integrating
  piecewise-linear baked segments over the pixel footprint, multiplying by
  analytic elliptical rounded-rectangle coverage (mirroring
  `iced_animate::geometry`), applying one-time blue-noise triangular
  dithering, and blending directly into `iced_wgpu`'s active render pass with
  hardware `wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING`.
- Oversized segment stores and dynamic uniform pools shrink automatically
  after consecutive lightly used frames (`SHRINK_IDLE_FRAMES`).

### Software rendering (`texture_cache/src/gradient/software.rs`)

- Runs `animate/src/gradient` (`filter.rs` + `paint.rs`) per pixel into
  retained RGBA image strips (up to 4 Mi pixels per strip, anchored to
  256-pixel local squares), unpremultiplied cleanly for `iced_tiny_skia`'s
  image load so the stored premultiplied bytes match the computed bytes.

### Far inputs contract

- Within 2⁴⁰ device pixels (~1.1 × 10¹² px) of the gradient box, centre, or
  line start, `f64` localisation preserves repeat phase and stop positions to
  reference precision.
- Beyond 2⁴⁰ up to `f32::MAX`, repeat phase and sub-stop placement are
  unspecified, while drawing remains panic-free, repeatable, finite (clamped
  in `f64` before narrowing to `f32`), and bounded to valid colours of the
  gradient.

## Dithering and quantisation

Dithering is enabled by default (`GradientLayer::dither(false)` disables it)
and runs once in the target's stored encoding (`animate/src/dither.rs` and
`shader/gradient.wgsl`):

- **Noise:** triangular PDF in `(−1, 1)` stored levels formed from two offset
  reads of the deterministic 64×64 void-and-cluster blue-noise table
  (`BLUE_NOISE`), zero-mean over every 64×64 period, anchored to the gradient
  box's rounded device origin modulo 64 so whole-pixel scrolls and tile splits
  keep a stable pattern.
- **Endpoints & flat fills:** alpha 0 stays transparent, alpha ≥ `1 − 2⁻¹²`
  (`OPAQUE`) stays 255 undithered, and constant-colour footprints skip
  dithering so solid regions stay flat.
- **Validity:** colour channels are clamped to `srgb_cap(qa)` in linear-light
  sRGB targets (or `qa` in encoded-sRGB targets) so stored premultiplied
  colour never exceeds its alpha.

## Animation (`animate/src/structured.rs`, `animate/src/gradient/motion.rs`)

`GradientLayer` accepts `Anim<GradientMix>`. `Gradient` implements `Target`:

- `Motion::to(key, curve, gradient)` animates leaf by leaf (structured
  springs/eases) with default options.
- `Motion::to_with(key, curve, gradient, GradientAnimation { reference, stops, discrete })`
  supplies the gradient box (allowing `to <corner>` and radial size keywords
  to convert to lengths and interpolate), the stop-colour interpolation space
  (`ColorAnimation`), and discrete switch timing (`Discrete`).
- **Correspondence (CSS Images 4 §7.4):** matching function, repeating flag,
  interpolation method (D2), and stop count (or common cycle `lcm(n₁, n₂)`
  when both repeat) interpolate leaf by leaf keeping spring velocity;
  non-corresponding gradients cross-fade with per-term spring weights clamped
  to `[0, 1]` and normalised. Leaving terms below `PRUNE_WEIGHT` (`0.25/255`)
  are dropped; past `MAX_TERMS` (8), the oldest terms freeze into one
  `Snapshot` term rasterised lazily in 256×256 half-float tiles (`mix.rs`).
- **Discrete switches (D4):** length/percentage mismatches switch once on a
  monotonic timeline (`Discrete::Timeline` or `Discrete::SpringThreshold`).

## Invalidation

A changed gradient invalidates only the union of its previous and current
painted bounds in its innermost enclosing `Layer`'s layout space (propagated
outwards through ancestor maps). A dropped `GradientLayer` state invalidates
its last painted region automatically, so removing a gradient from a cached
layer clears it without application intervention.

## Tests

- Unit tests in `animate/src/gradient/` (CSS worked examples, fix-up, colour
  spaces, gamut mapping, footprint filter accuracy, structured motion,
  snapshots).
- `animate/tests/browser_vectors.rs`: recorded Chromium/Firefox vectors.
- `texture_cache/tests/gradients.rs`, `gradient_storage.rs`,
  `corner_coverage.rs`: GPU vs CPU parity, storage quantisation, blue-noise
  properties, and elliptical corner coverage.
- `workspace_tests/`: independent `f64` reference evidence tests against
  `gradient_reference` (smooth, polar, discontinuous, centre, minified,
  corners, far boxes, and cross-fades).
