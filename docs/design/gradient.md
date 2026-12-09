# Gradients

CSS gradients — `linear-`, `radial-` and `conic-gradient()` and their
`repeating-` forms — filling a rounded rectangle on both backends.

## Current architecture

- **`animate/src/values/`:** the shared CSS value model (`Length`,
  `LengthPercentage`: an affine `Offset` or a `min()`/`max()`/`clamp()`
  expression, resolved against a reference length).
- **`animate/src/color.rs`:** CSS Color 4 colour spaces, interpolation,
  missing components, hue fix-up and Ray Trace gamut mapping. The
  rounded-rectangle coverage (`geometry`) and the blue-noise dither
  (`dither`) are crate internals, shared with `iced_texture_cache` through
  `iced_animate::__internal`.
- **`animate/src/gradient/`:** backend-free gradient arithmetic, public as
  `iced_animate::gradient`:
  - `mod.rs`: the authored value (`Gradient`, shapes, stops, hints,
    `LineOffset` with its unit: `px`/`percent`/`fraction` for linear and
    radial, `deg` for conic).
  - `resolve.rs`: `Gradient::resolve(size)` gives an encoding-agnostic
    `Resolved`: geometry in `f64` (`Geometry`), the stop list fixed up
    (Images 4 §3.5.3) into stop pairs, `sample(t, encoding)` and
    `sample_at(point, encoding)` (the exact colour, premultiplied, in the
    storage encoding), `line_length`, `period`.
  - `bake.rs`: a resolved gradient baked, once per storage encoding, into a
    piecewise-linear premultiplied ramp (`BakedRamp`): every colour space,
    missing component, hue method, gamut mapping and hint is evaluated here.
    A segment is cut until its chord stays within `TOLERANCE` (0.02 of a
    level) at its midpoint and quarter points, or is shorter than
    `MIN_PIECE`.
  - `interpolate.rs`: `Interpolate` for `Gradient` and `GradientMix` (CSS
    Images 4 §7.4) as a pure function.
  - `motion.rs`, `prefix.rs`: structured animation (`GradientMix`,
    `GradientAnimation`, `Target` for `Motion::to` / `Motion::to_with`,
    snapshots).
- **`texture_cache/src/gradient/`:**
  - `mod.rs`: `GradientPaint`, `GradientLayer`, `GradientCache`,
    `GradientRenderer`, region invalidation. A paint takes a `Gradient`,
    `GradientMix`, `Resolved` or `Arc<Resolved>` and resolves again when its
    gradient box changes size.
  - `ramp.rs`: **the one evaluator both backends run.** A draw packs each
    term's baked ramp into a store of `vec4<f32>`s measured from one
    reference pixel near what is drawn; `shader/gradient.wgsl` evaluates the
    store on the GPU, and `Store::shade` is the same arithmetic in Rust,
    function for function, for the software backend and for snapshot
    rasters. The backends read the same packed numbers and agree by
    construction, to the GPU's rounding of its own `f32` operations.
  - `gpu.rs` + the static `shader/gradient.wgsl`: one shader compiled
    synchronously, a tight quad per draw, a 128-byte dynamic uniform block,
    the per-frame storage buffer of term headers and segments, a shared
    64×64 `R8Unorm` blue-noise texture, and hardware premultiplied blending
    inside iced's render pass.
  - `software.rs`: the same evaluator run over the visible device pixels
    into retained image strips drawn 1:1 by `iced_tiny_skia`. A raster is
    the same bytes however it is split into strips or tiles.
  - `mix.rs`: cross-fade terms and the snapshots that bound deep
    cross-fades, rasterised lazily in 256×256 half-float tiles, in parallel
    by rows.
- **`gradient_reference/`:** an independent `f64` adaptive cubature oracle.
  The tests that use it live in the unpublished `workspace_tests` crate.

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

| Kind | What |
|---|---|
| EXT | Conic gradients interpolate `from`, centre and stops by index (§7.4 lists no conic form). |
| EXT | Two ends with different interpolation methods cross-fade. |
| EXT | Hints belong to their stop interval; an absent hint is that interval's midpoint. |
| INTERP | A "combination of length and percentage" is a position with both parts, or a list mixing px-only and %-only positions. |
| INTERP | In the fix-up's step 3 a transition hint bounds a run of unpositioned stops (Chromium's reading): `red, 20%, blue, green 100%` puts blue at 60%. |
| DEPART | A repeating gradient of period zero is drawn as the evenly spaced average of its line's colour (Images 3 §3.3's construction, hints and space included); any representable non-zero period is drawn as such, its pixels box-filtered (which converges to the average), with no threshold switch. |
| INTERP | At a position shared by several stops the colour is the last stop's (right-continuous). |
| INTERP | Hint limits: H ≤ 0 gives C = 1 for P > 0; H ≥ 1 gives C = 0 for P < 1. |
| EXT | Two-value ellipse extents: a corner keyword on an axis is √2 × that axis's side distance. |
| EXT | Dithering (CSS: "UAs may dither"). |
| EXT | Elliptical corners, and a gradient box separate from the painted shape. |
| INTERP | Footprint filtering averages in the premultiplied storage encoding (`Encoding::Linear` on wgpu by default; `Encoding::Srgb` on tiny-skia and under `iced/web-colors`). |

Note on Images 4 §3.3.2: the draft's prose example `conic-gradient(red -50%,
yellow 150%)` quotes #f50 / #fa0, whereas the normative stop rules (and
Chromium 158 / Firefox 160) give #f40 / #fb0 (one quarter and three quarters).
Luminate follows the stop rules.

## Browser comparison

Recorded browser vectors from headless Chromium 158 and Firefox 160
(`browser_vectors.json`, checked by `iced_animate`'s `browser_vectors`
tests):

- **Gamut:** both browsers clip out-of-gamut interpolated colours; Luminate
  gamut maps per CSS Color 4 §14.2 (Ray Trace).
- **Zero period:** both browsers draw a zero-period repeating gradient as its
  last stop; Luminate draws the average (above).
- **Two-value radial extents:** rejected as invalid by both browsers; a
  Luminate extension.
- **Hints:** a hint coinciding with a stop (`red, 0%, blue`) takes the H = 0
  limit in both browsers, as Luminate does.

## Pipeline

1. **Resolve** (`resolve.rs`, `f64`): fix up stop positions, convert each
   stop into the interpolation space (keeping out-of-gamut values, carrying
   missing components forward, Color 4 §13.4, and marking powerless hues
   missing), and build stop pairs (missing components filled, hues fixed up,
   §13.6, premultiplied, §13.5, hint exponents). A hint that does not follow
   a stop is a debug assertion in the builder; resolve warns once and drops
   it.
2. **Bake** (`bake.rs`): one ramp per storage encoding, made once and shared
   by every draw of that resolution.
3. **Pack** (`ramp.rs`): per draw, each term's ramp is measured from a
   reference point near what is drawn, the only `f64` step: positions are
   subtracted in `f64`, whole periods taken out, and only then narrowed to
   `f32`. The GPU measures from the visible rectangle's centre pixel; the
   software backend from the centre of each 256-pixel device cell.
4. **Shade** (`ramp.rs` / `gradient.wgsl`): per pixel, each term's ramp is
   box-filtered over the pixel's footprint clipped analytically to the painted
   shape's straight edges (`grid = 1`, or `4×4` near a radial or conic centre).
   Where the gradient line is oblique, the footprint is integrated across its
   minor axis over 4 strips (for radial or conic terms, each strip measured at
   its ends and middle so rings and rays keep their curvature), and adaptively
   refined from 4 to 16 strips (splitting each curved radial/conic strip into
   two halves, `halves = 2`) when the bend estimate exceeds an output level
   once encoded (`abs(bend) * slope > 1/256`). Terms are weighted and summed
   for cross-fades. Only pixels cut by a rounded corner arc (`cover < sides`)
   are supersampled at `8×8` (or `16×16` when a repeating linear or radial term
   has a period finer than half a pixel, `fine_period()`), each sub-pixel
   weighted by the share of it the shape covers. Both backends evaluate all
   terms of a `GradientMix` in one pass (bounded on wgpu only by GPU storage
   buffer capacity; `MAX_TERMS = 8` applies only to animation compaction in
   `iced_animate`). Decimation under a tight GPU store merges
   segments only within continuous runs, so a hard stop is never smoothed.

### Far inputs

- Within 2⁴⁰ device pixels (~1.1 × 10¹² px) of the gradient box, centre or
  line start, the measuring above keeps repeat phase and stop positions to
  the precision of the `f64` reference.
- Beyond 2⁴⁰ up to `f32::MAX`, repeat phase and sub-stop placement are
  unspecified; drawing stays panic-free, repeatable, finite (clamped in
  `f64` before narrowing) and bounded to valid colours of the gradient.

## Dithering and quantisation

Dithering is on by default (`GradientLayer::dither(false)` turns it off) and
runs once, in the target's stored encoding (`iced_animate`'s internal
`dither` module and `shader/gradient.wgsl`):

- **Noise:** triangular PDF in `(−1, 1)` stored levels from two offset reads
  of a deterministic 64×64 void-and-cluster blue-noise table, zero-mean over
  every 64×64 period, anchored to the gradient box's rounded device origin
  modulo 64 so whole-pixel scrolls and tile splits keep a stable pattern.
- **Endpoints and flat fills:** alpha 0 stays transparent, alpha ≥ `1 − 2⁻¹²`
  stays 255 undithered, and constant-colour footprints are not dithered.
- **Validity:** colour channels are capped so a stored premultiplied colour
  never exceeds its alpha.

## Animation

`GradientLayer` accepts `Anim<GradientMix>`. `Gradient` implements `Target`
and `Interpolate`:

- `Motion::to(key, curve, gradient)` animates number by number (structured
  springs or eases); `Motion::to_with(.., GradientAnimation { reference,
  stops })` supplies the gradient box (so `to <corner>` and radial size
  keywords become lengths) and the stop-colour interpolation
  (`ColorAnimation`).
- **Correspondence (CSS Images 4 §7.4):** the same function, repeating flag,
  interpolation method and stop count (or the common cycle `lcm(n₁, n₂)`
  when both repeat) interpolate number by number. Positions and hints
  interpolate as §7.4 specifies, and the colour-stop fix-up (§3.5.3) applies
  to the blended values when drawn. An omitted position, or an implicit
  hint, stays omitted while both ends omit it; if only one end omits it, the
  other end's value blends with the omitted end's fixed-up value.
- **Cross-fades:** non-corresponding gradients cross-fade with per-term
  spring weights clamped to `[0, 1]` and normalised. Leaving terms below
  `PRUNE_WEIGHT` (`0.25/255`) are dropped; past `MAX_TERMS` (8), the oldest
  terms freeze into one snapshot term (`mix.rs`).
- **Discrete changes** (a length/percentage mismatch, a different keyword
  where a box is needed) switch once by CSS's 50% rule.
- `Interpolate::interpolate` is the pure form: corresponding gradients
  blend, repeating ones through their common cycle, others switch at
  `t = 0.5`; a `GradientMix` blends, or else cross-fades by weight.

## Invalidation

A changed gradient invalidates only the union of its previous and current
painted bounds in its innermost enclosing `Layer`'s layout space (carried
outwards through ancestor maps). A dropped `GradientLayer` invalidates its
last painted region, so removing a gradient from a cached layer clears it.

## Tests

- Unit tests in `animate/src/gradient/` (CSS worked examples, fix-up, colour
  spaces, gamut mapping, baking, structured motion, interpolation) and in
  `texture_cache/src/gradient/` (the evaluator against an exact box filter,
  decimation keeping hard stops, one paint in either encoding).
- `iced_animate`'s `browser_vectors` tests: recorded Chromium/Firefox
  vectors.
- `iced_texture_cache`'s gradient suites: GPU against CPU, variants, timing,
  renderer and background use, elliptical corner coverage.
- `workspace_tests`: `gradients::evidence` and `gradients::storage` against
  `gradient_reference` (smooth, polar, discontinuous, centre, minified,
  corners, far boxes, cross-fades, the stored encoding).
