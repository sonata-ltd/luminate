# Gradients

CSS gradients — `linear-`, `radial-` and `conic-gradient()` and their
`repeating-` forms — filling a rounded rectangle on both backends. They
replace the former `Radial`/`radial_gradient`.

- `animate/src/values/`: the shared value model. `Length` (absolute, a
  property that takes no percentage), `LengthPercentage` (an affine
  `Offset`, allocation-free, or a `min`/`max`/`clamp` expression), resolved
  against an explicit reference length.
- `animate/src/gradient/`: backend-free arithmetic.
  - `mod.rs`: the authored value (`Gradient`, shapes, stops, hints).
  - `color.rs`: colour spaces, missing components, hue methods, gamut
    mapping, and the `f32` per-sample decoder.
  - `resolve.rs`: geometry, stop fix-up, segments and their integrals, and
    the GPU layout (`Packed`).
  - `field.rs`: the parameter `t` of each shape.
  - `filter.rs`: the footprint filter.
  - `paint.rs`: coverage, dither and quantisation.
- `texture_cache/src/gradient/`: the paint and the widget (`mod.rs`), the
  software raster (`software.rs`) and the GPU pipeline (`gpu.rs`, with
  `shader/gradient.wgsl` mirroring the arithmetic operation for operation).
- `gradient_reference/`: an independent `f64` reference, used by tests
  only (`texture_cache/tests/gradient_evidence.rs`).

## Semantics baseline

The CSS editor's drafts these semantics follow, fetched on 2026-11-24. The
drafts carry no usable commit id; they are identified by date and by the
SHA-256 of the fetched HTML (first 16 hex digits).

| Spec | Draft | sha256 |
|---|---|---|
| CSS Images 3 | ED 8 Oct 2026 | 2db61d36c5eac5d3 |
| CSS Images 4 | ED 3 Nov 2026 | 9edc0471e0602e84 |
| CSS Color 4 | ED 23 Nov 2026 | 75c9fe300638596b |
| CSS Shapes 1 | ED 16 Nov 2026 | 3e3dbe998f3bc031 |
| CSS Backgrounds 3 | ED 16 Dec 2025 | aa2be61194727348 |

Extensions (EXT), readings (INTERP) and departures (DEPART) are listed
here, and labelled where the code implements them:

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
| D12 | INTERP | The footprint filter averages in the premultiplied storage encoding (gamma-encoded sRGB by default). This differs from item 2's level-of-detail reductions, which average in linear light, at composite time. |

Also noted: Images 4 §3.3.2's example `conic-gradient(red -50%, yellow
150%)` gives #f50 at 0° and #fa0 at 360°. Those values are a third and two
thirds of the way from red to yellow. The stop rules (and the same draft's
radial example) give a quarter and three quarters: #f40 and #fb0. That is
what is implemented and tested (`conic_stops_outside_the_turn_shape_its_colours`).
Chromium 158 and Firefox 160 agree with the stop rules (recorded in
`texture_cache/tests/data/browser_vectors.json`).

## Browser comparison

`tools/browser-harness/` (gitignored, local only, never used by ci.sh or
the tests) renders cases in headless Chromium and Firefox. The recorded
vectors are committed in `texture_cache/tests/data/browser_vectors.json`
and checked by `animate/tests/browser_vectors.rs`. Findings, 2026-11-24:
- **Gamut:** both browsers clip out-of-gamut interpolated colours (for
  example `in oklch` from #1A1 to #23F gives (0, 150, 186) mid-way, the
  clipped value). Luminate gamut maps as Color 4 §14.2 requires, giving
  (0, 134, 145) there.
- **Zero period:** a zero-period repeating gradient is drawn as its last
  stop by both browsers. Luminate draws the Images 3 §3.3 average
  (rgb(75%, 50%, 75%) for red, white, blue).
- **Two-value radial extents** (`closest-corner farthest-side`, and even
  `closest-side farthest-side`) are rejected as invalid by both. D9 has no
  browser behaviour to compare against.
- **Hints:** a hint on a stop (`red, 0%, blue`) is the H = 0 limit in both,
  as D8 reads it.

## Pipeline

Per gradient, on the CPU, in `f64`:
1. Resolve and fix up the stops (Images 4 §3.5.3).
2. Convert each stop into the interpolation space. Out-of-gamut values are
   kept, missing components are carried forward (Color 4 §13.4), and
   powerless hues become missing.
3. Build one segment per stop interval: missing components filled from the
   other end, hues fixed up (§13.6), premultiplied (§13.5), and the hint
   exponent.
4. Integrate each segment's decoded colour, `∫g` and `∫(u − start)g`, and
   sum them into a **moment tree** (`resolve::moment_tree`): a complete
   binary tree in heap order whose every node holds `Σ m0` and
   `Σ (m1 + (start − first)·m0)` of its own segments, `first` its own first
   segment's start. A run of whole segments is `O(log n)` nodes
   (`filter::whole`; the shader takes the same nodes in the same order),
   each shifted by at most the run's length: no cancellation however far
   along the line it is. (Review round 6, finding 4: prefix sums from the
   line's start, subtracted, made five identical opaque greys 10⁶ along
   the line 3% too bright and too opaque.)

Each field is measured from its own **origin** (`Field::origin`): a
linear gradient from a point of its line, a radial or conic gradient from
its centre. A linear `t` is CSS's position on the line (from the corner
the line starts at, `0%`) less the origin's: `Resolved::origin_t` is the
difference, and every `t` of a resolved gradient — `sample`, segment
positions, the period's start — is measured alike. As resolved, a linear
gradient is measured from its **first stop** (round 7), a point before it
at a negative `t`.

**Positions are kept in `f64` and narrowed near what is drawn** (round 8).
Resolution keeps every stop, hint and segment bound (and a repeating
gradient's first stop and period) in `f64`, measured from the line's
start (`resolve::Exact`); each stop pair is cut and integrated in its own
frame, from its midpoint, so its pieces' bounds and moments are as precise
wherever the pair is. `Resolved::measured_from(p)` re-measures a linear
gradient from any point `p` of the box (`f64`): its positions less `p`'s
place on the line, subtracted in `f64` and only then narrowed to `f32`; a
repeating gradient's positions are moved as well by the whole periods that
bring its first stop nearest `p` (a fused multiply-add: the phase is kept
to `f64`'s rounding of `p`'s place). The moment tree's shifts are
differences of the `f64` positions, so it is the same from every origin
and is shared; the segments' own moments are their own. Conic gradients and nearby radial gradients measure from the centre.
For distant rings, the CPU places a reference radius and its stops in
`f64`. Both renderers evaluate the change in distance from that radius
using the local pixel offset. In ellipse coordinates, for reference
radius `R`, unit normal `n` and offset `d`, the change is
`dot(d, 2n + d/R) / (1 + length(n + d/R))`. This retains curvature and
repeat phase without subtracting two nearly equal single-precision
distances. The CPU subdivides strongly curved distant footprints, and
the GPU uses its raster fallback for those draws. The renderers measure from a point near what they draw
(`Device::localise`): a whole device pixel, whose `f32` position is the
point, its place in the box computed from that very value in `f64`, so a
pixel's offset from it and the gradient's positions measured from it
agree exactly. The software path measures each **256-pixel square** of
what it rasterises from the square's centre (`Device::shade_rect`, both
CPU rasters: the software backend's strips and the `wgpu` fallback), the
squares anchored to the gradient box's corner, so a paint scrolled by
whole pixels takes its squares with it and a raster split anywhere is the
same bytes; the GPU measures each draw from the centre of the square
holding the centre of what shows (one point per draw, `Params.fields`,
the gradient packed per draw: within a 16 384-pixel target a pixel's
offset from it is held to `2^-10` of a pixel at worst); a snapshot's
tiles each from their own centre. (Review round 8: measured from the
first stop, `linear-gradient(red -1e9px, blue 0, green 100px)` had blue
and green 10⁹ from the origin, rounded to multiples of 64 — green at 128
— and an animation moving the red stop re-rounded them every frame.)
Origin independence is tested: the same gradient measured from points 0.5
to 4 096 units from a pixel draws it within 1.4 ulps of its offset
(`measuring_from_anywhere_draws_the_same_gradient`); on the device, from
points up to 5 000 pixels away, within one level, 351 of 192 000 pixels
differing at all (`moving_the_point_a_paint_is_measured_from_keeps_its_pixels`);
scrolling, clip changes and layer tile splits draw the pixels they share
alike on both backends (`far_content.rs`). The line's direction is exact
on the axes (`sin_cos_degrees`: `cos 90°` in floating point tilted `to
right` by 6e-17, 6e13 units at the top of a box
1e30 tall). A snapshot's texels are placed and sampled in `f64` too
(`Grid::sample_device`, `texels_for`), and the shader samples relative to
the first texel it was given, placed in `f64` on the CPU.

**Far inputs: the contract (review round, 2026-12-02).** Exact (held to
`gradient_reference` as stored, like any gradient) while the line
coordinates the shown pixels are evaluated at — measured from the box,
the centre or the line's start, in device pixels — are within 2^40
(1.1·10^12): `f64` then places the point a paint is measured from to
2^-12 of a pixel, so the phase of a repeating gradient and the position
of every stop are a pixel's footprint's to the reference's precision
(`gradient_evidence` `far_gradient_boxes_meet_the_stored_reference*`:
boxes 1e9 and 1e12 px away, every pixel ≤ 1 level). The
`distant_rings` and `distant_calc` evidence tests check 4 px rings and a
hard edge at `calc(50% + 10px)` at both distances. Past 2^40, up to
`f32::MAX`, the measuring point's place on the line is that `f64`
rounded (at 1e30 to 2^47 pixels), so where a repeating gradient's
periods fall, and which side of a stop that far out a pixel is, are not
specified. What is: drawing does not panic or fail; every pixel is a
colour of the gradient (opaque where the gradient is, each channel within
its stop colours' stored range: never a value of overflowed or undefined
arithmetic, the shader handed nothing it could overflow, `shader_safe`);
and an unchanged draw gives the same bytes every frame
(`gradient_evidence` `far_past_the_exact_range_keeps_the_contract*`:
boxes 1e20, 1e30 and 1e38 px away, scales 1 and 1.5, both backends).
Recommended over restricting the geometry (refusing such boxes): it
keeps every finite `f32` input drawable; exact far evaluation would need
the line coordinate in extended precision on both backends.

Per sample, in `f32`, identical on both backends:
5. Find the segment (a binary search), apply the hint, and lerp the
   premultiplied colour in the interpolation space.
6. Unpremultiply and decode to **linear destination RGB** (sRGB).
7. **Gamut map** (Color 4 §14.2.5–6, Ray Trace, at most four steps); an
   in-gamut colour is unchanged.
8. Encode for storage (sRGB curve with `web-colors`, linear otherwise) and
   premultiply.

Per pixel:
9. **Footprint filter.** The box filter of the sample over the pixel's
   footprint, through the actual map from device pixels to the gradient
   box. `t` is linearised over the pixel. It is distributed as a trapezoid,
   integrated exactly over whole segments and periods (moments, themselves
   integrated adaptively) and by 3-point Gauss–Legendre over partial
   pieces. A hinted segment's pieces are graded toward the steep end of
   its easing `P^e` — `|e₂| + 4` halvings (at most 16), `e₂` the binary
   exponent of `e`, taken exactly on both paths — so a hint near 0 or 1 is
   filtered as accurately as a linear segment (measured: within 0.07 of a
   step of the `f64` reference over random and extreme hints). Each stop
   pair's interval is cut, once, into pieces on which that quadrature is
   accurate for the **decoded** colour — a hue route through HSL's
   sectors, a gamut boundary or a transfer function's knee can turn
   sharply where the interpolation is smooth (`filter::split`: a piece is
   kept when its quadrature agrees with an `f64` adaptive integral of the
   decoded colour within 10⁻⁴ per unit length; pieces keep their pair's
   parameter, `Segment::origin`). A footprint within one piece is
   integrated in its own coordinate `v = u − s`, so far along a line
   (where `s ± ½` rounds to one value) it keeps its width; a footprint
   wholly in a pad is the pad's colour, decided before any endpoint is
   built; elsewhere the weights are normalised by their own mass over
   what `f32` represents. Near a conic centre the pixel is integrated over
   the angles its footprint covers, exactly (a fan of four signed
   triangles from the centre; along an edge `r²·dθ/dλ` is constant). A
   radial pixel is integrated over the radii it covers: `A(τ)`, the
   footprint's area within radius `τ` in the ellipse's metric (y scaled by
   the ratio), is exact (a circle–polygon intersection, each edge taken in
   its own frame, so a circle far smaller than an edge's distance from the
   centre is not lost to cancellation), and the colour is `∫ g dA`, with
   `dA/dt` linear on each piece (cut at the vertices' radii and,
   geometrically, towards the edges' nearest points) fitted to the exact
   areas of the piece's two halves. It takes that path within 16 reaches
   of its centre, measured in the ellipse's metric (a thin ellipse curves
   within a few pixels of its centre's row however far along it), and
   wherever the circles bow across the footprint by more than a small
   part of `t`'s spread (`curves_across`: `32·T² > |x|·H`, `T` the
   footprint's extent along the circle, `H` across it; the trapezoid's
   coverage of a hard edge is otherwise off by about `T²/(24·|x|·H)` —
   0.75 of a step at a repeating ellipse's seam 16 reaches out, before
   this). A conic pixel past 16 reaches is cut into sub-footprints
   wherever the rays tilt across it enough to misplace an edge
   (`conic_split`, review round 8): the trapezoid takes the angle as
   affine, so an edge's ray, `d` across from the pixel's centre, is
   placed at `d` where it crosses the footprint `h` out along the radius
   at `d·(1 + h/r)`; it covers `d·m(d)·f(d)/r` more or less of the
   footprint (`m(d)` the chord's mean radial offset, `f(d)` the
   footprint's density across the radius; `conic_bend`, closed form, within
   1% of a brute-force chord integral). That is zero for a footprint
   symmetric about the radius and largest, `H/(4r)`, for a needle at an
   angle to it with the edge at its end. Where it could pass a third of a
   step of a full-range edge (`768·bend > r − reach`), the footprint is cut
   along each column in proportion to the columns' lengths, doubling until
   every piece is within (at most 32 a side), and each piece takes the
   trapezoid. Found by the far class at 600 cases: a repeating Oklch conic
   gradient, its seam near the end of a needle 6 units long at 45°, 62
   units (20 reaches) from the centre, was 2.05 steps off a reference that
   had converged (the same value to 10⁻⁸ at depths 9, 11 and 13; the
   affine model's own mean, brute-forced, was 2.06 off the exact one,
   the filter 0.03 off that); 0.002 since. Extending the exact fan instead
   was tried and is worse far out: its four signed triangles cancel to the
   footprint's area, 4.6 steps off for a needle 80 reaches out. A pixel
   square bends at most `0.06·reach/r` (past a third of a step inside 46
   reaches, where such pixels take 2×2 or 4×4 pieces). Flatness
   (the dither) treats a cut pixel as not flat. Measured: the far class
   2.054 → 0.285 steps over 600 cases (the 7 unconverged cases are those
   before, all narrow repeats); the neighbours
   (`conic_edges_across_footprints_far_from_the_centre_match_the_reference`:
   hard 15° sectors, isotropic, 4:1 and needle footprints, 20 to 300
   reaches, every 7°) 2.60 → 0.26 steps. A **zero-width** ellipse (`t = |x − c|`) is filtered exactly
   from the footprint's x extent alone: the trapezoid in `u = x − c`
   folded at the cusp (fixed subdivisions there were 5.4 steps off at the
   reviewer's pixel, review round 5 finding 4). **Invariant axes:** every
   shortcut is decided from the footprint's extent along the axes the
   field varies in — a zero-width field's (filter, dither flatness) from
   x alone, so stretching the footprint along y changes nothing (a
   y-stretch of 10⁸ once turned it to the last pad's colour through the
   radial `far` limit, finding 5); the radial `far` limit and the centre
   gates from the whole footprint, radial and conic fields varying along
   both. The disk integral's angles are taken by the shared `atan2`
   polynomial (WGSL's `atan2` and `acos` may be off by 4 096 ULP), and no
   longer from the angle `Θ(τ)` of each circle inside the footprint (a
   small difference of angles near 2π on a needle-thin footprint): with
   both, a 1000-to-1 ellipse drew 3 steps apart on CPU and GPU. Subdivision remains only
   where these do not apply (a degenerate footprint). Measured against a
   brute-force `f64` reference over 5 000 random cases (every space and
   hue method, hints, hard stops, repeating, anisotropic footprints,
   centres, zero-width and zero-height ellipses, ellipses to 10⁴ to 1,
   zero-width footprints stretched along y up to 10⁸, boxes to 2·10⁷ px):
   within 0.09 of a step, 0.07 at radial centres; per class linear
   0.084, radial 0.059, conic 0.022, zero width and zero height under
   0.001, thin ellipses 0.066, huge boxes under 0.001
   (`FILTER_ACCURACY_CASES=5000 cargo test --release …
   the_filter_matches_the_reference`). **The reference's own accuracy**
   (`reference` in `animate/src/gradient/tests.rs`): adaptive 4×4
   Gauss–Legendre cells, each split while the sum of its quarters
   disagrees with it, by that rule or (where the cell's `t` reaches a
   feature) by a 5×5 Gauss–Lobatto rule with nodes on its sides and
   midlines — the nested rule alone misses an edge just beside a midline,
   where the symmetric weights of a cell and its quarters agree exactly
   however wrong both are; every cell whose exact `t` interval reaches a
   stop, a repeat's seam or the conic seam is split to depth 7 whatever
   its estimate says (a stripe narrower than the nodes' spacing hides
   from any estimate); the error estimate is the sum of the leaves'
   differences (taken signed, it underestimated stripes threefold). A
   case whose estimate exceeds 0.05 of a step (a tenth of the target),
   even three levels deeper, is not compared: the property fails — or,
   on a repeat narrower than the footprint in the field's metric (134 of
   the 5 000, all repeating thin ellipses: hundreds of rings across a
   pixel), lists it as not verified. The estimate is checked against
   closed forms (`animate/src/gradient/oracle_tests.rs`: hard stops under
   axis-aligned, rotated, sheared and needle footprints; stripes of
   0.7 and 0.05 px periods under footprints 7 to 20 px; clamped ramps; zero-width bands with coincident
   stops; zero height; conic wedges at, by and off the centre; hard and
   repeating rings on a circle and a 100-to-1 ellipse; exact areas by
   polygon clipping and disk–polygon intersection): over 286 cases the
   filter is within 0.025 of a step of the closed form, and the reference
   is never further from it than its own estimate (plus 0.002 for `t`
   rounded to `f32` before sampling) nor falsely converged. Against a
   deeper reference (`the_reference_converges`, the property's first
   600 cases, truth at minimum depth 6, feature depth 9, maximum 12;
   546 measured, the rest beyond the truth's own budget or tolerance):
   the property's reference never exceeds its estimate and is off at
   most 0.012 of a step (conic; linear 0.0001, radial 0.0005, thin
   ellipses 0.0002) where it claims convergence; without the feature
   depth (the round-4 reference) it claimed convergence 0.11 and 0.084
   of a step off on two thin ellipses (estimates 0.041 and 0.009) — the
   two cases the test runs by default. A global minimum depth of 7 also
   fixes them, at 6 to 70 times the time per class; the feature depth
   costs at most twice, so the global minimum stays 4. The filter is
   within 0.008 of a step of the truth on every measured case.
   Without the Lobatto rule and the feature depth (depths 4 to 9, a 5×5
   Gauss–Legendre check), the closed forms found the reference up to
   0.21 of a step off with estimates of a third to a thirtieth of that:
   a ring edge at a dyadic position hiding in every level's blind zone
   (0.17, estimate 0.005), a 0.02 px band under a skewed footprint.
   Limits: a conic pixel more than about 10⁵ px from its centre,
   or a footprint over 10³ times longer than wide about one, is resolved
   only to `f32`'s angle (about 3·10⁻⁵°). Ellipses thinner than 10⁴ to 1
   are not measured.
   Limits, the same on both paths: a centre or footprint past `f32`, or a
   footprint over a million periods or turns, takes the average (a
   repeating or conic gradient) or the pads' (a footprint reaching past
   `f32` either side). A line some 10¹⁹ units long, whose second moments
   overflow `f32` (`Resolved::finite` false), takes the centre's colour
   unfiltered. A period past `f32` does not repeat. Trapezoid weights are
   formed from halves and reciprocals so finite inputs never overflow, and
   never underflow either: the ramps are integrated against weights of
   order 1/a and the result divided by b, so neither a·b nor 1/(a·b) is
   formed (a footprint of 10²³ once lost all coverage that way). A
   footprint a million times wider than where a non-repeating radial
   gradient's line lies from the pixel is the last pad's colour
   (linearising `t` across it would not give that; a conic centre is
   integrated exactly, below). These limits are property-tested against
   their expected values (the angular coverage of the footprint at a conic
   centre, the average,
   the pads by the trapezoid's mass, the centre's colour for a vanishing
   footprint), from Jacobians of 10⁻³⁰ to 10³⁶, not only for finiteness;
   quantisation reads a NaN (which no path produces: property-tested over
   extreme inputs) as 0. A footprint that is not a number (an overflowing
   map) counts as reaching past `f32`.
   WGSL guarantees neither infinities and NaNs nor comparisons with them,
   and leaves the result of an overflow undefined. So the shader decides
   finiteness by bit pattern (the exponent field all ones), forms no sum
   that could overflow before comparing (`|s| ≤ f32::MAX − a`), and is
   never given geometry whose arithmetic could overflow: where a shown
   point relative to a field's origin (in the gradient box, for a
   snapshot), the scale, a stop position or a period passes 10¹⁸ (or the
   integrals overflow), the `wgpu` path draws that gradient from the CPU's
   raster. Property-tested on the GPU (CPU and GPU within 1 step) on three
   adapters.
   A GPU compiler may also treat `f32` arithmetic as real: the test
   machine's Vulkan driver turned
   `(s + h) − (s − h)` into `2h`, so a footprint `f32` had rounded to
   nothing 10⁸ along the line kept its width on the GPU and integrated to
   nothing (transparent pixels; review round 6). Every sum the filter's
   rounding is the point of — the footprint's ends, period and turn
   reductions and shifts, `piece`'s resolution test — passes through
   `opaque` (an XOR of its bits with a uniform that is always 0), which a
   compiler cannot fold without knowing the uniform's value.
   *Shader algebra audit* (round 7, item 6). `tests/shader_algebra.rs`
   runs each cancellation pattern the shaders hold, as written and through
   `opaque`, on the adapter at hand and asserts the guarded forms round as
   the CPU does. Measured: the RTX 3050 (NVIDIA's Vulkan driver) folds
   every pattern with a shared operand — `(s + h) − (s − h)`,
   `(a + b) − a`, `f + (x − f)`, `(y − o) − (x − o)`, `1 − (1 − x)` — and
   reassociates `((r + w) − r) − w` to `(r + w) − (r + w)`, 0; Intel's
   Xe and llvmpipe (Mesa) fold `(a + b) − a` and `f + (x − f)`. None
   reassociated distinct operands (`x − (y − z)`), distributed
   `(r − d)(r + d)` or fused `a − b·c` there. Guarding only the last step
   was not enough: `piece` passed `r + w` through `opaque` but not the
   subtraction after it, and the RTX 3050 still folded the test, so a
   repeating radial gradient whose stops start 10⁸ px out integrated its
   centre pixels' unresolved pieces over coinciding ends (196 levels off
   the CPU; `a_repeating_radial_far_from_its_stops_draws_its_centre_as_the_cpu`).
   Each step of the test, and the width, now pass through `opaque`.
   Left as written, because folding them only removes a rounding the CPU
   makes and changes no decision: `weight_over`'s `(y − o) − (x − o)`
   (the interval's width either way, zero exactly when its ends meet),
   `local`'s ramp widths `outer − inner` (`b` exactly, against `f32`'s
   `b` within 2⁻²⁴·a with `b ≥ 10⁻⁴·a`), and the fan's and the disk's
   edge vectors `vᵢ₊₁ − vᵢ` (the Jacobian's column exactly, against the
   rounded vertices' difference: the vertices lie within 16 reaches of
   the centre for the fan, and in the disk's own scale for the disk; an
   edge the CPU rounds to nothing turns through no area either way, though
   it may add a cut). The
   other shaders (composite, 3D context, blur, reduction, hash) hold no
   sum with a shared operand; the reduction and the hash are integer
   arithmetic.
   **Parity contract** (round 8). What the GPU path promises against the
   CPU path, and so what the shader must keep from a compiler's algebra:
   (1) *scope:* every paint the shader draws (inside `SHADER_RANGE`; one
   past it is drawn from the CPU raster, byte for byte); (2) *bytes:* on
   every adapter tested (RTX 3050, Iris Xe, llvmpipe, all Vulkan) each
   stored premultiplied byte within 1 of the CPU's, dithered or not, so
   composited over an opaque background within 2 (a level of colour and
   one of alpha in opposite directions, `c + 255 − a`); (3) *accuracy:*
   both paths within the class targets of the `f64` reference
   (Evidence); (4) *guarded* (`opaque`): an operation whose `f32` rounding
   the CPU's result depends on for a decision (which period or turn a
   value is in, whether a piece is resolved, a branch) or whose rounded
   value must agree with another rounded value it is combined with (a
   footprint's ends and the mass between them); (5) *unguarded:* an
   operation whose real-number form only removes a rounding the CPU makes
   and changes no decision, a few ulps of the values involved.
   Measured against it (round 8): `gradients.rs`'s 21 GPU tests on each
   adapter (CPU ↔ GPU, including `both_backends_agree`, now at most 1
   everywhere on all three; `extreme_inputs_draw_as_on_the_cpu`;
   `a_repeating_radial_far_from_its_stops_…`), and `shader_algebra.rs`
   extended with every remaining candidate in the shader's own shape. Per
   adapter, the plain forms: the RTX 3050 folds `(s + h) − (s − h)`,
   `(a + b) − a`, `f + (x − f)`, `(y − o) − (x − o)`, `1 − (1 − x)`,
   `((r + w) − r) − w` and `local`'s `outer − inner`; the Iris Xe and
   llvmpipe fold `(a + b) − a` and `f + (x − f)` only; none folds the
   fan's or disk's edge vector, the fan's `t1`, `partial`'s
   `s + p·(e − s)` or the quadrature node `½(a + b) + ½(b − a)·x`, and
   none fuses a multiply-add. Every guarded form rounds as the CPU on all
   three. Per guard, ablated on the RTX 3050 (each group's `opaque`
   removed, the shader rebuilt and checked to carry the change): the
   sample's period reduction, `shifted`'s origin, the repeat's and the
   turn's interval ends, `reduce`, the box filter's ends, the trapezoid's
   ends and `piece`'s test — each alone — leave all 21 tests passing. So
   do the folds forced in the source (the real-number result written in,
   so no driver's choice is involved): `piece`'s test as 0 (round 7's
   196-level failure, which no longer reproduces; why is not
   established),
   the box width as `a` (round 6's fold), the period reductions as
   `t − L·⌊x/L⌋`, and `weight_over`'s width as `y₀ − x₀` (an unguarded
   candidate). No current test therefore evidences any guard; they are
   kept, as before, pending a decision (see the round's report): each
   still guards a decision the CPU's rounding makes, but none of the 21
   tests reaches an input where it changes a byte.
   **The quotient of a decision (D17, item 4 takeover 12).** `opaque`
   guards the product `L·⌊x/L⌋`, not the quotient, and WGSL's `/` may be
   2.5 ULP off: on the AMD Radeon RX Vega M (RADV) `x/L` for x = 10⁹ + 64,
   L = 360 came out one ulp below the IEEE 2 777 778.0, so `⌊x/L⌋` took
   the period before (`shader_algebra`: 320, the CPU 0). Every period and
   turn decision `⌊x/L⌋` in the shader (the sample's and `reduce`'s period
   reductions, the repeat's and the turn's piece indices `ja`/`jb`, the
   conic's and the fan's `⌊s/360⌋`, `conic_angle`, the HSL hue's
   `⌊x/12⌋`) now divides through `divide` (`divide.wgsl`, the filter
   shader's integer long division, IEEE round-to-nearest-even, shared):
   the CPU's quotient on every adapter. `shader_algebra`'s guarded forms
   take it too: green on AMD and llvmpipe; with the old `/` (a probe since
   removed) red on AMD. Parity unchanged: `gradients`, `gradient_evidence`
   and `extremes` print the same numbers with either division on AMD and
   llvmpipe. No rendered case was found that the old `/` gets wrong
   (`far_periods_draw_as_on_the_cpu`: 288 far repeating lines, green with
   both). Cost, wall time per 1600 × 1200 frame read back
   (`tests/gradient_timing.rs`): on AMD, interleaved, median of three,
   old → exact: conic 50.1 → 55.1 ms (+10 %), repeating conic 51.9 → 59.8
   (+15 %), repeating radial 68.9 → 70.8 (+3 %), a minified repeating
   line 49.0 → 51.5 (+5 %), a 7 px one 50.6 → 50.5 (0 %), against a
   control that divides nothing at 40.3 → 41.7 (+3.5 %, the noise); on
   llvmpipe, one run each, +2 to +3 % (the control +2.7 %), the repeating
   conic +8 % (812.8 → 879.9 ms).
   **Loop-free (2026-12-01).** That `divide` was 24 steps of long
   division; inlined at its 14 call sites and unrolled, it made Mesa ANV's
   compile of the shader take 66 s and 3 GB (36 s and 1.9 GB without it),
   on the UI thread. It now estimates the quotient with `/` and corrects
   it with an exact integer remainder: the same bits on every input
   (§ The exact division).

   **Far from the origin** (review round 6): `t` is an `f32` in line
   units, so a pixel `X` units from the field's origin has `t` resolved to
   `f32`'s spacing at `X` — 1/1024 of a unit at 10⁴, 1/16 at 10⁶, 64 at
   10⁹ — and so are stop positions there and the footprint's ends, which
   move a hard stop's coverage by up to that share of a pixel. Since
   round 8 a linear gradient is drawn measured from a point near each
   256-pixel square (each GPU draw, each snapshot tile), its positions
   subtracted in `f64` first, so this is the distance from that point,
   never from a stop or the line's start: a stop 10³ to 10¹⁸ units from
   the stops in view leaves them exact (`far_content.rs`,
   `a_distant_stop_keeps_nearby_stops_exact`, still and animated). What
   remains: a radial or conic gradient is measured from its centre, so
   its detail far from the centre resolves to `f32`'s spacing there; a
   pair whose second moment overflows `f32` (stops some 10¹⁹ apart)
   makes the whole gradient take the centre's colour rather than
   integrate (`Resolved::finite`); and stop positions are `f32`s as given (`LineOffset`), so
   positions 10⁹ along the line are multiples of 64 units unless placed
   by the fix-up, in `f64`, between two (unpositioned stops). A period starting there is
   reduced to the same spacing (on the GPU by `x − L·⌊x/L⌋`, which
   agrees with the CPU's exact `rem_euclid` to that spacing, modulo the
   period; a run of whole periods is weighted at its mean position,
   rounded to the same spacing). Whole segments add no cancellation (the
   moment tree; the period's totals are formed about its start in `f64`),
   so constant colours stay exact (tested to 10⁹ along the line). Measured
   by the filter-accuracy property's far classes: near the origin of boxes
   5e3 to 3e38 a side, within 0.14 of a step (140 before);
   stops 10² to 10⁹ along the line (past 10⁴, one to five stops placed
   in `f64` between two 64 units apart, `to left`, the pixel near the
   box's corner), within 0.008 of a step (16.3 with `t` measured from
   the line's start, as in round 6, whose class reached only 10⁴: 0.02
   there, 33 before round 6); a stop 10³ to 10¹⁸ units before or after
   random stops in view (hard stops, hints), measured near the pixel as
   the renderers measure it (round 8's class), within 0.010 of a step. A snapshot's
   grid holds at most 2³¹ texels a side, so a frozen box wider than that
   at its scale is rasterised coarser than a device pixel, by design.
10. Multiply by coverage and opacity. The coverage is the shape's area
    within the pixel: straight edges exactly, and an elliptical corner as
    the square's area within the rectangle less the part of it the corner
    cuts away (its box outside its ellipse; normalised radii never let two
    cut-aways overlap). That part is split at the arc's 45° point, in the
    corner's own radii, into the rectangle from the corner point to it,
    wholly cut away, and two bands, each between an edge and the arc where
    the arc is within 45° of that edge. In a band the arc is a function of
    the position along it, its depth in from the edge
    `rb·u² / (1 + √(1 − u²))`, `u ≤ 1/√2` the offset out from the centre
    over the radius along the band: no cancellation, and smooth on the
    scale of that radius whatever the ellipse's aspect (the edge's tangent
    singularity at `u = 1` is the other band's). Where the arc crosses the
    square's sides is solved exactly (`ra·√(β·(2 − β))`, `β` the depth
    over `rb`); beyond those points the square is wholly in or out, and
    between them the arc alone cuts it and is integrated by three
    Gauss–Legendre points — at most 3·10⁻⁵ of a pixel, a band one interval
    across its whole 45° (round 7: the box filter of the ellipse's tangent
    half-plane before it was off by up to 0.072 of a pixel, and 0.302 by a
    corner curved more tightly than the pixel). Each corner is mirrored
    exactly (by negation) to a top-left one, and every length the area is
    made of is a difference of the pixel's own device coordinates where
    the pixel bounds it, so a pixel by a long side of a huge corner keeps
    its precision. A pixel covered in part is integrated in sub-pixels,
    each its own footprint-filtered colour times its own coverage, so it
    takes the colour of the covered part where the colour varies across the
    edge: 4×4, and finer (doubling, up to 32×32) while one sub-pixel would
    span more than a quarter of a repeating gradient's period, so a
    sub-pixel pattern meeting a corner is resolved too; the sub-pixels'
    areas sum to the pixel's. Radii are normalised per CSS Backgrounds 3,
    "Overlapping Curves", the factor `min(L / (r₁ + r₂))` formed in `f64`,
    where no sum of two `f32` radii overflows (review round 6: `f32::MAX`
    radii summed to ∞ and squared every corner; a 100 px square now gets
    50 px corners). An infinite radius is the limit of a huge one, as CSS
    draws it (round 7; it was square): the factor shrinks as `1 / R`, so
    every finite radius goes to 0 and every infinite one to
    `min(L / n)` over the sides with `n > 0` infinite radii — all
    infinite is a capsule. NaN and negative radii are 0.

    Nothing overflows or underflows for any finite shape and radius
    (review round 6: at a radius of 10²³ the old distance's squared
    gradient underflowed to zero and the corner was dropped): `u` and `β`
    are at most `1/√2` and `1 − 1/√2`, the depth and reach at most their
    radius. A corner whose smaller radius is under 2⁻²⁰ of the pixel is
    square (what it cuts away lies in a strip that narrow). The shader
    does the same, operation for operation (`band`, `cut_away`), with
    bounded loops (four corners, two bands, three points), and divides by
    a radius past 2⁶⁴ after scaling both sides by 2⁻⁶⁴: a GPU may divide
    as `x·(1/y)`, and `1/y` past 2¹²⁶ is subnormal and may be flushed to
    zero (a `f32::MAX` corner drew on the CPU only). Property-tested
    against an `f64` box-filtered reference (`tests/corner_coverage.rs`,
    the reference converged to 2·10⁻⁶) over the full `f32` range of sizes
    and radii, infinite ones included, at `paint::coverage`'s level and
    through the public renderer on both backends (CPU and GPU
    byte-identical). The tolerance is 10⁻⁴ of a pixel (worst measured
    over 5000 + 5000 random shapes 4.8·10⁻⁵, by a sharp corner too) and
    half an 8-bit step more for the renderer's pixels, which measure
    exactly that (quantisation), plus `2⁻¹⁹·M` near an arc whose
    corner's edges, radii or centre reach magnitude `M`: past about
    10⁵ px an arc's position is only as exact as `f32` holds those inputs.
    A device radius past `f32` (a shape past `f32` once scaled) is left
    square.
11. **Dither** once, at this first 8-bit write, then quantise, both in the
    target's stored encoding (§ Dithering and quantisation).
12. Composite (premultiplied source-over, by iced or the hardware).

The destination is sRGB on both backends. Display-P3 and other wide-gamut
input is supported and mapped to sRGB; this is not wide-gamut output. Only
steps 6–8 depend on the destination.

## The exact division

`divide(x, a)` (`texture_cache/src/shader/divide.wgsl`; shared by
`gradient.wgsl`'s period and turn decisions, `effect.wgsl`'s
unpremultiplication and `composite.wgsl`'s read quotient) is `x / a`
rounded to nearest, ties to even, as IEEE division rounds it. Until
2026-12-01 it found the significands' quotient by 24 steps of integer long
division; that function is kept as the reference
(`texture_cache/tests/data/divide_long.wgsl`). The loop-free one equals it
bit for bit on every input. Proof:

- **The same cases.** Both read the biased exponents `xe`, `ae` and return
  WGSL's `x / a` (the same expression) when either is 0 or 255: zero,
  subnormal, infinite or NaN operands. Otherwise both form the 24-bit
  significands `X`, `A` in `[2²³, 2²⁴)` and `e = xe − ae + 127`, and when
  `X < A` set `N = 2X`, `e = e − 1`, else `N = X`. So `A ≤ N < 2A`,
  `N < 2²⁵`, and `N` is even when `N ≥ 2²⁴`.
- **What the long division computes.** Its loop keeps
  `nₖ = 2ᵏ·N − 2·A·qₖ` with `0 ≤ nₖ < 2A` (each step subtracts `A` exactly
  when `nₖ ≥ A`, then doubles). After 24 steps `q = Q := ⌊2²³·N / A⌋` and
  `n = 2R` with `R = 2²³·N − A·Q`, `0 ≤ R < A`. `Q` is in `[2²³, 2²⁴)`
  since `1 ≤ N/A < 2`.
- **The estimate.** `f32(N)` and `f32(A)` are exact (`A < 2²⁴`; `N < 2²⁵`
  is even past `2²⁴`). WGSL bounds `/` by 2.5 ULP for a divisor in
  `[2⁻¹²⁶, 2¹²⁶]` (as Vulkan bounds `OpFDiv`), and `A` is; the quotient
  `ρ = N/A` is in `[1, 2)`, where an ULP is `2⁻²³`. So the estimate `est`
  is within `2.5·2⁻²³` of `ρ`; `est·2²³` is exact (a power of two, no
  overflow), and `q0 = u32(est·2²³)` truncates a value in range: `|q0 −
  2²³ρ| < 3.5`.
- **The remainder, exactly.** `R0 = 2²³·N − q0·A = A·(2²³ρ − q0)`, so
  `|R0| < 3.5·A < 2²⁶`. WGSL's `u32` arithmetic is modulo 2³²:
  `(N << 23) − q0·A` is `R0 mod 2³²`, and its bits read as an `i32` are the
  representative in `[−2³¹, 2³¹)`, which is `R0` itself.
- **The correction.** `k = R0 / A` (WGSL's `i32` division truncates; `A >
  0`), less 1 when `R0 − k·A < 0`, is `⌊R0 / A⌋`, and `r = R0 − k·A` is in
  `[0, A)`. Then `2²³·N = (q0 + k)·A + r` with `0 ≤ r < A`; division with
  remainder is unique, so `q0 + k = Q` and `r = R`. `2r` is the long
  division's `n`.
- **The rest is the same code** on the same values (`q = Q`, `2r = n`, `e`):
  rounding up past half (a tie to even), the carry to `2²⁴`, the exponent
  range (`e ≤ 0` or `e ≥ 255` take `x / a`), the sign. ∎

The premise is the `/` bound, and the margin is wide: the remainder is
exact while `|R0| < 2³¹`, i.e. for any estimate within 126 ULP of `ρ`
(`|q0 − 2²³ρ| < 127` and `A < 2²⁴`), fifty times what WGSL allows. Integer
operations are exact by the language. An adapter whose `/` is off by more
than 126 ULP for divisors in `[2²³, 2²⁴)` is outside WGSL; `divide` would
then be wrong there, as `/` itself is.

Tested (`texture_cache/tests/divide.rs`): on the CPU, models of both
functions operation for operation, the estimate the correctly rounded
quotient stepped by every error within ±8 floats and by ±16 and ±32 (all
within the bound; ±100 floats past 2 is 200 ULP and fails, as the proof
says it may), over every divisor's quotients nearest a rounding boundary
(an exact quotient, remainders 1, 2, `A − 1`, `A − 2` and around `A/2`,
4096 divisors), all 256 × 256 exponent pairs and the special operands,
600 000 random pairs, and, in release, every one of the 2²³ dividend
significands over 64 divisors (`every_dividend_significand_over_64_divisors`,
13 s; run once with `DIVIDE_SWEEP_DIVISORS=2048`: 2.9·10¹¹ checks,
all equal, 296 s on 16 cores); the long division
is checked against IEEE `/` too. On the GPU (Intel ANV, llvmpipe), the
shader functions themselves, `divide` against `divide_long`, over
1 074 888 inputs (937 719 on the exact path): bit for bit, and both the
CPU's IEEE quotient wherever it is normal.

## Backends

An independent `GradientRenderer` can pass each `GradientPaint` to
`rasterize`, including during an interrupted cross-fade. Supply the device
scale, translation, target clip and storage encoding. The callback receives
device rectangles and row-major premultiplied RGBA8 pixels ready to
composite. The paint handles its own viewport, coverage, gradient box and
frozen image sampling. The callback can upload each tile immediately.

- **CPU** (`software.rs`): `Device::shade` runs per device pixel of the
  visible part (paint ∩ clips ∩ target ∩ the viewport the renderer was
  last `reset` to ∩ the widget's viewport), in strips of at most 4 Mi
  pixels, so a fill never vanishes. The reset viewport bounds a paint
  drawn directly (into no texture) as the target bounds a recording, so
  raster work never exceeds what a frame can show, however large the
  shape or box (`testing::gradient_raster_pixels` counts it, on this path
  and on the GPU's CPU fallback). The `wgpu` path places its primitive
  through the same bounds. Pixel rectangles are `i32` with saturating
  edges; their sizes and strip steps are taken in `i64` or saturate, so a
  rectangle spanning all of `i32` cannot overflow. The image is drawn 1:1
  on whole device pixels with nearest sampling. Straight bytes are chosen so
  that tiny-skia's premultiplication reproduces the computed premultiplied
  bytes exactly (`unpremultiply`). One raster per widget, shared with the
  display list, so a live replay does not rasterise again.
  - **No target, no raster.** A raster — a gradient, composite, pane of
    glass or 3D context, on either backend — computes only what the
    frame's target shows, at its scale: the viewport the renderer was
    reset to, or the texture it records into. A renderer driven by hand
    is given its target first, with
    `TextureRenderer::begin_frame(FrameTarget)` (physical size and scale
    factor; it adopts the scale and resets to the target's logical
    bounds), and captures it with `screenshot_frame`, which refuses
    another target. A raster drawn by a renderer neither reset nor begun
    is an explicit error (`log::error!`, `testing::unbounded_rasters`)
    that draws nothing — never a crop, never a raster at a guessed scale.
    Nothing waits for the present (round 8: deferring to it read textures
    recorded again after the draw). A frame not begun is drawn at the
    scale of the last present or capture, and is shown only at that
    scale: a window's frame drawn before a scale change is not presented
    — the renderer adopts the new scale and reports the surface outdated,
    on which `iced_winit` redraws at once — and `Headless::screenshot` of
    such a frame is empty (`testing::frame_mismatches`).
- **GPU** (`gpu.rs`, `gradient.wgsl`): the primitive covers whole device
  pixels outwards, because iced's scissor rounds to the nearest pixel and
  would cut anti-aliased edges. The shader reads `@builtin(position)`.
  Each draw has a uniform slot; segments go into one growable store per
  frame: a storage buffer, or an `Rgba32Float` texture where the fragment
  stage has no storage buffers (WebGL2).
  - **Never drawn as nothing.** When a frame's segments exceed what the
    store can hold (`max_storage_buffer_binding_size`, or the texture's
    capacity), that gradient is drawn by the CPU path (`Device::shade`)
    into an image and blitted 1:1 (`textureLoad`, no filtering), with a
    `log::warn`. The bytes are the software path's. Only what can show is
    rasterised — the paint's visible part on the target — in tiles no
    larger than the device's texture limit (at most 4 096 a side); a paint
    with nothing that can show is skipped, so no draw ever runs the shader
    on parameters left from another. Tested with a simulated limit and
    tile size (`testing::simulate_gradient_store_limit`,
    `simulate_gradient_fallback_tile`).
  - A snapshot whose sampled texels do not fit one texture (a box shrunk
    far below the size it froze at samples the whole grid across a few
    pixels) is drawn the same way, from the CPU's raster, never uploaded
    past `max_texture_dimension_2d` (`simulate_gradient_snapshot_side`).
    Every GPU allocation the gradient path sizes from a rectangle — the
    store, the fallback tiles, the snapshot — is checked against the
    device's limits; property-tested with random box sizes from 1 to
    200 000 px resized with their state kept, at scales 1 to 3, directly
    and in cached layers (tiled, under a simulated small limit): six cases
    by default, 40 with `GRADIENT_RESIZE_LONG=1`.
  - **Specialised pipelines (2026-12-01).** The whole shader was one
    pipeline, and drivers inline every call (Mesa ANV took 66 s and 3 GB
    to compile it, on the UI thread, at the first gradient drawn). A draw
    is now drawn by the pipeline of its `Variant` (`gpu.rs`): the field
    kinds past linear and solid (radial, conic, zero-width), a period, a
    snapshot term, and the colour spaces (none, one of the eleven decoder
    kinds, or any) its terms use, read from the headers the shader reads;
    a cross-fade's is the union of its terms'. Its shader is
    `gradient.wgsl` with the blocks of every other feature left out
    (`//#if a | b` … `//#else` … `//#endif`, resolved by `specialise`):
    each block is code a runtime test of the term's header keeps every
    term of that draw from reaching, so a variant executes the operations
    the whole shader executes. With every feature on, the text is the old
    shader token for token (`every_feature_is_the_shader_before_the_split`,
    a hash), and `tests/gradient_variants.rs` draws ~60 paints (every
    kind and space, repeating, unions, snapshots, far periods; 1× and
    1.5×, dithered and not, over black and white) through their variants
    and through the old shader (the long division included) on the same
    adapter: byte-identical on Intel ANV and llvmpipe (33 variants
    reached). 416 variants exist (32 feature sets × 13 colours); each is
    built once per pipeline on first use. Their size is held to recorded
    budgets: the instructions of the naga 27.0.3 SPIR-V after inlining
    (each call replaced by its callee, recursively; loops counted once;
    `inlined_instructions`), at most the line in
    `src/gradient/shader_budgets.txt` (`every_variant_is_within_its_budget`;
    the old shader was 76 653 for every draw and fails all 416). Sizes
    ran from 18 329 (`linear/none`) and 19 265 (`linear/srgb_curve`) to
    76 308 (every feature); since the CPU's share (below) from 10 523 and
    10 985 to 21 353. Compile at the split, one pipeline, Mesa's cache off
    (`shaderprobe`; today's, below):

    | shader | Intel ANV | llvmpipe |
    |---|---|---|
    | before the exact `divide` (HEAD 2504116) | 36.3 s, 1.90 GB | 6.2 s, 0.67 GB |
    | whole, long division (before) | 66.4 s, 3.02 GB | 16.3 s, 0.76 GB |
    | whole, loop-free `divide` (every feature) | 38.8 s, 2.31 GB | 7.5 s, 0.68 GB |
    | `linear/srgb_curve` | 2.7 s, 0.25 GB | 3.2 s, 0.39 GB |
    | `linear/oklab` | 2.6 s, 0.25 GB | 2.8 s, 0.39 GB |
    | `radial/oklab` | 8.4 s, 0.68 GB | 3.5 s, 0.46 GB |
    | `conic/oklch` | 14.2 s, 0.99 GB | 4.7 s, 0.62 GB |

    (Peak RSS of the probe process, `VmHWM`; llvmpipe's includes its own
    ~80 MB.)
  - **Interactive Vulkan software rendering.** Mesa llvmpipe defers
    expensive native compilation until a fragment variant first draws,
    even when pipeline creation finishes in the background. On this
    adapter a window keeps the complete CPU raster as its gradient source.
    Paint, placement or visible-area changes produce a new raster. Unchanged
    fills reuse their tiles and schedule no pipeline-readiness redraw.
    This path retains the WGPU target's sRGB storage, dithering, rounded
    coverage and linear-light blend. A small compute pass applies the
    ordinary fixed-point source-over to the stored bytes. Its tables
    precompute the destination contribution at each source alpha. The
    color encoding lookup uses the upper 12 fixed-point bits and one exact
    midpoint comparison. Targets without the required transfer usages use
    the ordinary exact raster blit. Headless WGPU draws continue to render
    the shader directly for deterministic single-frame captures.
  - **Pipelines built in the background (decision 4, 2026-12-01).** A
    window's renderer never compiles on the UI thread. A draw whose
    variant's pipeline is not built yet starts its build on a thread of
    its own (`wgpu::Device` is `Send + Sync`; wgpu-core holds no device
    lock across the driver's compile, and wgpu-hal's Vulkan device locks
    only its render-pass cache before `vkCreateGraphicsPipelines`) and is
    drawn from the CPU's raster meanwhile (the CPU fallback above: the
    software path's bytes, blitted). Its widget's `GradientCache` keeps
    the build it waited for. When the build is over, `gradient::wake`
    wakes the application: iced 0.14 gives library code no handle on a
    window from another thread (a widget may ask only its own window,
    from its own `update`), so the wake goes through iced's runtime —
    `wake_on_pipelines`, a task started with the application that issues
    `window::Action::RedrawAll` after each build (no message), or
    `pipeline_wakes`, a subscription whose items the application maps to a
    message it ignores (iced redraws every window after a message).
    `iced_luminate::application` and `daemon` start the task themselves
    (a task in `boot`, not a subscription: iced's builder replaces the
    program's subscription with the application's own). On the redraw the
    fill sees its build over, invalidates its region in the layers around
    it (as a change of paint does) and draws again: through the pipeline.
    The settle mechanism (at most one frame per frame) and D15's
    publication subscription (not built) were checked and give no hook for
    a wake from another thread. A headless renderer (tests, screenshots)
    builds at once: nothing would show a later frame. A build that fails
    is logged and leaves its gradients on the CPU's raster. Builds run one
    at a time in the process (side by side, the overview's six peaked at
    2.7 GB on ANV; one at a time 1.6 GB, the page drawn at 2 s, every
    pipeline in by 33 s, Mesa's cache off).
    `tests/gradient_background.rs` follows the path end to end on a
    headless renderer told to build in the background
    (`testing::build_gradient_pipelines_in_background`): the first frame is
    the CPU raster's bytes, the task yields `RedrawAll` when the build is
    over, and the next frame is byte for byte the frame of a renderer that
    built at once — drawn directly and inside a cached layer.
  - **The CPU's share: the shader runs only the fast path (build round,
    2026-12-02).** D89 put the exact footprint (sub-pixels cut to the
    straight edges and refined until decided, the conic sweep, the radial
    disk) into the shader: Mesa ANV then took 50–72 s to compile a conic
    variant and a small conic+period/hwb paint cost 449 ms a frame. Now
    every pixel the exact algorithm takes anywhere but its fast path is
    computed on the CPU by the very function the CPU raster runs
    (`Device::shade_local`, with the draw's own measuring point) and handed
    to the shader as stored bytes (`gradient/edges.rs`): a pixel the shape
    covers in part, one near a radial or conic centre, a conic or radial
    pixel whose range of `t` holds a jump of the colour, a radial one
    where the circles bow across it (`Resolved::takes_exact_path`, the same
    predicates in the same order as `pixel_local`). They are found
    geometrically — bands about the straight edges and the corners' arcs,
    a disk about each centre, a band along each conic jump's ray, an
    annulus about each radial jump's circle, the margins derived in
    `edges.rs` — and each candidate is kept where the predicate holds;
    `edges::tests::every_exact_pixel_is_listed` checks pixel by pixel that
    nothing is missed. The store holds, per shown row, the columns the fast
    path draws and the listed pixels by column; the shader looks a pixel
    up (one row read, a binary search) and draws the fast path only where
    it is not listed. The share is computed once per paint, placement and
    visible area and kept while drawn (`testing::gradient_edge_work`
    counts it); a share of many pixels is shaded on several threads. A
    share past 4 Mi candidates, or a term with more than 4 096 jumps in
    view, draws the paint from the CPU's raster whole. The shader also
    reads each term's header and its tables (the blue noise, `DECODED`,
    `CAPS`) as uniforms — WGSL `const` arrays read at a runtime index,
    llvmpipe built on the stack for every pixel: a full-frame linear
    gradient took 590 ms there, now 70 — keeps its colour decoding to one
    site per integration path and its small loops from being unrolled.
    Compile, the pipeline alone, Intel ANV, Mesa's cache off
    (`measure_pipeline_compile_times`, a machine shared with other builds):
    every measured variant 0.66–0.99 s (`linear/oklab` 0.80 s,
    `radial/oklab` 0.66 s, `conic/oklch` 0.76 s, `conic+period/hwb`
    0.99 s); llvmpipe 0.16–0.76 s (D89 in the shader: 50.7 s for
    `conic/srgb_curve`, 71.8 s for `conic+period/hwb` on Intel). The
    tables as `const` arrays alone had cost 1–3 s of that on Intel.
    A paint drawn from the CPU's raster while its pipeline builds keeps
    that raster while drawn unchanged, and the raster runs on several
    threads.
    The first frames (finish pass, 2026-12-02; llvmpipe, where a page's
    first frame and the frames its pipelines land in were 199 ms): (1)
    when a pipeline lands, a share not yet computed is computed on a
    thread of its own if the paint's raster of the very same placement
    was drawn last frame (a windowed renderer), and that raster is drawn
    until the share is ready; the share then wakes the window
    (`wake::notify`, as a build does) and the next frame is the shader's.
    The screen shows the raster it already showed, then the one switch to
    the shader the pipeline's landing makes anyway (above); a paint
    without its raster at hand (moved, resized, a headless renderer, a
    cached layer recorded again: its engine keeps no raster from its last
    recording; `tests/gradient_background.rs`)
    computes its share at once, as before. (2) A raster's tiles are
    computed on threads of their own, started in `prepare` and waited for
    in `render` (`FallbackTile::upload`, before the frame's commands are
    submitted): one frame's rasters side by side, beside the rest of its
    preparation; the frame draws the same complete raster. (3)
    `radial_disk`'s edge frames are computed once per pixel instead of
    per radius (the same operations on the same values: the same bits,
    checked by hashing the CPU rasters of the `edges` corpus before and
    after; 1.5–2× faster on the exact radial pixels on one core: 31–59 µs
    each before, 18–27 after, on a loaded machine). The rest of a
    page's first frame on the CPU is
    the exact pixels' own arithmetic (the shared `atan2` polynomial and
    the colour decoding), on llvmpipe beside the driver's own threads.
    Eight full-frame gradients (1024×768, `tests/perf.rs` `gradients8`):
    27.5 ms of GPU time a frame on Intel before, 10.3–11.5 ms after; on
    llvmpipe 0.9–1.3 s before, 146 ms after.
  - **The step from the CPU's raster to the shader** is visible in
    principle: they agree to the byte on most draws but not all (measured,
    `gradient_variants.rs` `measure_the_cpu_raster_against_the_shader`,
    51 paints × 1×/1.5× × dither). Re-measured after D68 (takeover 36: both
    now quantise in the stored encoding): on Intel ANV 132 of 204 draws
    identical (64 of 102 undithered, 68 of 102 dithered), on llvmpipe 140
    of 204 (73 and 67); every difference at most 1 level on both. Before
    D68 the same corpus differed by up to 4 levels undithered (one outlier
    of 13) and 13 dithered: a linear step near black. A gradient first
    drawn while its pipeline builds changes by that much, once, when the
    pipeline replaces the raster (accepted, decision 4 Q3).
  - WGSL's `atan2` may be off by 4096 ULP and `sin`/`cos` by 2⁻¹¹, so the
    angle is a shared polynomial (odd, degree 15, under 1.5e-7 rad in
    `f32`).
  - The cube root is `pow` plus one Newton step.
  - Every constant is emitted from Rust into the shader source as an exact
    `f32` literal (`color::wgsl_constants`), so both paths compute with the
    same bits.

## Dithering and quantisation

The dither is on by default; `GradientLayer::dither(false)` turns it off.
Both are done in the encoding the target **stores** (D68, 2026-12-01).

- **The stored encoding.** tiny-skia computes sRGB-encoded premultiplied
  values (`Encoding::Srgb`) and stores them as computed. `wgpu` computes
  linear-light premultiplied values (`Encoding::Linear`, D60/D62) and draws
  into `*Srgb` targets (every cache is `CACHE_FORMAT`, `Rgba8UnormSrgb`;
  the window's surface is sRGB whenever the adapter offers one): such a
  target stores each colour channel as the sRGB encode of the linear
  premultiplied value it is given, and alpha linearly. So on `wgpu` the
  stored level of a colour channel is `255·encode(c)`, not `255·c`. (A
  target whose format is not sRGB — the logged surface fallback — stores
  values as computed, and is quantised as computed.) Until D68 the shader
  rounded the linear value to `1/255` and let the target encode it: near
  black one linear step is up to 13 stored levels (`encode(1/255)` is
  level 12.7), and `gradient_evidence` measured pixels 7 levels high on
  Intel, undithered, against the reference in linear storage.
- **What 1/255 means:** one quantisation interval of the stored encoding:
  one stored level. The noise is triangular (TPDF), its support (−1, 1)
  level: peak amplitude just under one level either way, peak to peak just
  under two, added in levels before the single rounding to nearest.
- **The noise sequence:** `n(x, y, c) = (B[p₁] + B[p₂] + 1)/256 − 1` for
  channel `c` (0–3), `B` the 64×64 blue-noise table (void-and-cluster;
  `paint::BLUE_NOISE`, the same bytes in the shader), `p₁ = ((x + 13c) mod
  64, (y + 7c) mod 64)`, `p₂ = ((x + 13c + 19) mod 64, (y + 7c + 32) mod 64)`,
  `(x, y)` the device texel less the gradient box's rounded device origin
  (see Coordinates). Deterministic and the same on both backends and the
  `wgpu` CPU raster (`paint::noise`, `gradient.wgsl` `noise`). Every value
  is a multiple of `1/256` in (−1, 1); each table value appears 16 times,
  so over every 64×64 period each channel's noise sums to exactly 0
  (`gradient_storage.rs` `the_noise_is_unbiased_over_its_period`). It is
  anchored to the gradient box, never to a target, tile or texture.
- **The quantisation, exactly** (`paint::quantise`, the shader's
  `quantise`), of a premultiplied `(r, g, b, a)` with noise `n`, `NaN`
  read as 0:
  1. `a` is clamped to `[0, 1]`; `a = 0` stores `(0, 0, 0, 0)`, no noise.
  2. Alpha's level: 255 from `1 − 2⁻¹²` up (no noise; see below), else
     `round(255·a + n_a)` clamped to `[0, 255]`. Alpha is linear in every
     target, so it is never encoded.
  3. Each colour channel `v`, clamped to `[0, 1]`, in the stored encoding:
     `e = v` as computed, `e = encode_srgb(v)` for an sRGB target (the
     extended sRGB encode, the same `f32` function as the colour code).
  4. Its level `k = round(255·e + n)`, clamped to `[0, cap(qa)]`. As
     computed `cap(qa) = qa`; for an sRGB target `cap(qa)` is the largest
     `k` with `decode(k/255) ≤ qa/255` (a table made in `f64`,
     `paint::srgb_cap`): the stored premultiplied colour never exceeds its
     alpha in the space the target blends in.
  5. Rounding is to nearest, an exact half away from zero, on both
     backends (Rust's `f32::round`; the shader's `round_away`, as WGSL's
     `round` takes a half to even). Clamping follows the rounding.
  6. Written: `k/255` as computed; for an sRGB target, the colour as
     `D[k]`, the `f32` nearest `decode(k/255)` (a table made in `f64`,
     `paint::srgb_decoded`, emitted into the shader and the fallback's
     blit), which the target stores back as `k`: it is a level's centre,
     so a conversion off by less than half a level stores it exactly
     (checked for every level, `every_level_stores_itself`).
- **Where (once):** in the gradient's own draw — the shader's `quantise`,
  or `paint::quantise` for tiny-skia and the `wgpu` CPU raster — before its
  source-over onto the target. The decode-then-encode around an sRGB
  target is the identity on `k`, not a second rounding. Drawn over other
  content, the blend's result is stored with the target's own rounding:
  that is the composite (one rounding per store, D57), not a second
  quantisation of the gradient. Layer textures, tiles, surfaces, LOD
  reductions and composites never dither again.
- **Endpoints:** a value at 0 or at its cap can only move inwards by the
  noise and is clamped back, so within a level of either end the noise is
  clipped (at an exact 0 a pixel stores 1 with probability 1/8: the mean
  is up 1/8 level there); elsewhere the triangular noise makes the
  rounding error's mean independent of the value.
- **When:** exactly once, when the gradient's own pixel is first written to
  an 8-bit target.
- **Where not:** alpha 0 and 1 are kept — 1 from `1 − 2⁻¹²` up
  (`paint::OPAQUE`, review round 8): a fully covered opaque pixel's
  alpha is a sum normalised by its own mass and came out up to
  `5.1·10⁻⁵` under 1 (an opaque conic gradient, scales 1 to 3), on either
  backend at different pixels; a pixel truly that near opaque loses at
  most 0.06 of a level of alpha on average; dithered, about half such
  pixels stored 254, a level of every channel over a light background, two
  between the backends where the colour's dither also differed (the
  llvmpipe "repeating radial @1.5, dithered, over white" difference of 2;
  present on all three adapters and on the CPU,
  `a_dithered_opaque_gradient_stays_opaque_on_both_backends`) — and pixels whose footprint
  lies in one constant colour are not dithered, so flat fills stay flat.
- **Coordinates:** the target texel minus the gradient box's rounded
  origin, modulo the table's 64-pixel period. Whole-pixel moves move the
  pattern with the content, and tiles equal the single texture. The
  anchor is kept as its phase in `0..64` (`dither_phase`: the origin,
  placed on the device in `f64` from the box's logical corner — rounded
  to `f32` it is whole pixels off past 2²⁴ at a scale that is not a power
  of two — rounded and reduced in `f64`, where an `i32`
  saturated past ±2³¹ and the subtraction overflowed), the texel's offset
  from it is `(x mod 64 − phase) mod 64` (`pixel_phase`), and
  `paint::noise` adds its read offsets wrapping, exact modulo 64: no
  coordinate overflows. The shader is given the same phase, so its
  `i32` pixel index minus it stays small; its noise indexing is
  unchanged.
- **Known limits:** grain magnifies with a magnified layer, and fractional
  moves re-phase the pattern at rounding steps.

## Animation

`GradientLayer` takes an `Anim<GradientMix>`: a `Gradient`, a cross-fade
(`GradientMix`), or a handle on either. `Motion::to(key, curve, gradient)`
animates a gradient leaf by leaf (structured springs, the plan's R4), and
`Motion::gradient` takes options: the gradient box (`reference`), the space
stop colours move through (`StopAnimation`), and how a discrete change is
timed (`Discrete`).

- **The engine** (`animate/src/structured.rs`). Every number of a
  structured value is a *leaf*: its own one-component track, so every
  curve applies unchanged. A spring keeps its velocity across a retarget;
  an ease restarts its progress. The same engine animates
  `LengthPercentage` expressions and `TransformOrigin`.
  - **Correspondence** (R4.2): affine parts always correspond; a `min`,
    `max` or `clamp` node pairs with the first unpaired node of the target
    with its operator and arity, operand by operand.
  - **A changed curve is a retarget** (duration, spring tuning, family,
    repeat, delay), with the scalar track's rules, for every leaf — and
    for a transition's progress: an ease restarts from where it is, a
    spring retunes keeping its velocity. A pending switch's timeline starts
    anew from what is shown (one that has switched stays switched).
  - **Velocity** (R4.3): corresponding leaves keep position and velocity.
    Nodes the target lacks send their coefficient to 0 and keep moving;
    nodes new in the target enter at coefficient 0, at rest. The resolved
    value is continuous in position and velocity at the retarget.
  - **Removal is exact**: a node whose coefficient rests at exactly 0 is
    dropped. There are no depth caps; resolution always uses the current
    reference length.
  - **Branch changes** (R4.5): where a `min`/`max`/`clamp` changes branch
    the resolved velocity jumps (leaf velocity is not the resolved
    value's); the position does not.
- **Gradients** (CSS Images 4 §7.4; R4.6–R4.10, `gradient/motion.rs`).
  - Explicit forms: a linear direction becomes an angle (two keywords more
    than 180° apart turn the short way); a radial size becomes two lengths
    (a circle an ellipse). A `to <corner>`, a size keyword or a circle's
    percentage radius needs the box: with `reference` it converts, without
    it two such keywords that differ cross-fade. Stop positions follow the
    fix-up's order (Images 4 §3.5.3): every position, a stop's or a hint's,
    clamped to the largest before it, then omitted positions spaced between
    those. Percentages with pixel hints need at most the greatest of each
    unit. When the maximum needs more operands, each authored position or
    hint has one set of motion tracks shared by all later maxima. A frame
    resolves the prefix maxima in one pass at the current line length.
    Matching layouts of authored stops and hints retain their individual
    springs across retargets. When the layout changes, the outgoing maximum
    can keep contributing until its coefficient settles at zero.
    A hint stays within its interval, with a midpoint where none is authored (D3).
    The conversion changes nothing that is drawn (property-tested on random
    gradients, every leaf read as if moving), and each part at rest — the
    geometry, the positions with the hints, each stop's colour — reads as
    authored (keywords, omitted positions, missing components), so a
    retarget changes only what moves.
  - **Keywords converted** once the box is known (a size keyword whose
    radii follow a moving centre) keep the motion they had: the lengths
    move at the radii's rate of change then.
  - **Retired structure goes**: expression nodes whose coefficient rests
    at 0 are dropped inside every live state (geometry, stop positions,
    hints), as from a length animated alone; property-tested by cycling
    random targets of any shape and returning to a simple one.
  - **Keyword directions** never accumulate turns: a keyword's angle is
    brought back into [0°, 360°) before the next retarget (its motion
    unchanged), then §7.4's short-way rule applies.
  - **Correspondence**: the same function, repeating or not, the same used
    interpolation method (D2), and the same stop count unless both repeat.
    Corresponding gradients move leaf by leaf: angle or centre and radii,
    each stop's position and colour, each hint. At rest the value is the
    authored target, exactly.
  - **Repeating gradients** correspond whatever their counts: both lists
    are indexed through their common cycle (Λ = lcm of the counts, stop k
    being stop k mod n shifted by ⌊k/n⌋ periods), materialised as leaves,
    and collapsed back to the target's own list once at rest. The copies
    carry their source's motion plus ⌊k/n⌋ times the period's (stops and
    hints alike); a hint at a boundary between periods, which the source
    lacked, moves as the mean of its two stops. A cycle that
    a gradient could not hold (more than `MAX_ITEMS` stops and hints)
    cross-fades instead.
  - **Representable state** (review round 4). Every number the animation
    state is built from — a period, a copy (`value + turns·period`), a
    midpoint (an omitted position, a hint, a boundary hint), a copy's or
    midpoint's velocity — is formed in `f64` and rounded to `f32` once, so
    it is past `f32` only when the value itself is, never through an
    intermediate (`b − a` of two finite ends, `turns·period`). A value
    still past `f32` is not representable, and nothing is published
    before everything is checked:
    - a repeating pair whose common cycle is not representable (its
      period, a copy's or a hint's position, or a velocity a copy
      implies, past `f32`) does not correspond: it cross-fades, the state
      shown untouched. This matches drawing, where a period past `f32`
      does not repeat (`resolve`): such a cycle has no copies to show. (A
      period past `f32` always puts the last stop's first copy past it.)
    - a gradient whose leaves are not representable (a stop colour past
      `f32` in its leaf space, e.g. an HSL colour some 10⁶¹ in Oklab; a
      converted position or velocity, or the target, of a stop colour
      retargeted into another space) is held whole: shown exactly as
      authored, moving only by cross-fading in or out.
    - a size keyword whose radii (or their rate of change) are past `f32`
      in the box given stays a keyword, as with no box.
    - when a weight is rebased (below) onto a total near 0, its velocity
      is formed in `f64` (`total²` underflows `f32`); one still past `f32`
      is 0. Snapshot weights are summed in `f64`.

    Property-tested: random gradients with extreme finite positions,
    hints, colours, angles and boxes retargeted across shapes, stop counts
    (through common cycles) and options; every published leaf (value,
    velocity, target) and every read gradient finite, and each materialised
    copy where its source is, a period on — both built at one instant and
    moving then settling, across all of `f32`'s range (positions, colour
    components and boxes). The spring under each leaf runs in `f64` (round
    5): a move across most of `f32`'s range, whose `ω·x₀` or `from − to`
    is past `f32`, stays finite; a position a bounce carries past `f32`,
    or a velocity past it, reads saturated at ±`f32::MAX`. An ease (round
    6) blends `from + (to − from)·eased` in `f64`, rounded once and
    saturated at ±`f32::MAX`: a move across `f32`'s range is finite, an
    overshoot past it stops at its edge, and an easing returning `NaN`
    holds the value shown (intended, round 7: the value the run started
    from on its first frame, else the last one published, until the
    easing is a number again; the run still lands exactly on its target
    at its end — `CurveKind::Ease`; tested on scalar tracks and through
    a gradient animation). The `Interpolate` blends of `Length`,
    `Offset` and `LengthPercentage` expressions (transitions, transforms)
    do the same, a `t` outside `[0, 1]` included; `LengthPercentage`
    arithmetic otherwise (a copy a period on) still rounds unsaturated, so
    a copy past `f32` is found not representable. A hue's renormalising
    shift saturates likewise (the value moves by exactly the shift), as do
    a snapshot's summed weight, velocity and target. The property runs under every curve
    family as well: springs of every bounce, every easing (overshooting
    custom ones included), delays, and counted, alternating, gapped and
    endless repeats; every published leaf finite, and at rest the target
    unless an even number of alternating runs brings it back to where the
    last cycle started.
  - **Stop colours** (R4.7) move in CSS `<color>` interpolation's default
    space: gamma-encoded sRGB when both colours are legacy, Oklab
    otherwise; premultiplied, rectangular, no hue route. The gradient's own
    method governs its colour line only. `StopAnimation::In` chooses
    another space; a polar one gives hue leaves, unwrapped on each retarget
    against their current position by the method, renormalised far from 0
    (the motion unchanged); a missing or powerless target hue keeps the
    leaf where it is, a powerless current hue jumps (invisibly). Leaves are
    never clamped; used values are (alpha, chroma, a legacy channel). Under
    a bouncy spring a hue need not move monotonically.
  - **Discrete changes** (R4.8): a pair failing only §7.4's third
    constraint (a mix of lengths and percentages, D4) switches abruptly,
    once. Under a spring the switch is at an instant computed once — the
    retarget's frame plus the curve's delay plus half the spring's
    perceptual duration — and compared with the engine's clock, so it does
    not depend on frame sampling; a frame exactly at it shows the target.
    Under an ease it is CSS's threshold on the curve's own progress (an
    overshooting easing can cross more than once). `Discrete::Timeline`
    gives a duration and an easing (switching at the first instant the
    easing reaches 0.5); `Discrete::SpringThreshold` follows a spring's own
    progress and switches at every crossing. A retarget before the switch
    starts a new timeline from what is shown; going back to what is shown
    needs no switch.
  - **Cross-fades** (§7.1). Gradients that do not correspond are terms of
    the value, each weighted by a spring leaf: the old terms' weights go to
    0, the new one's rises from 0. The rendered weight is the spring's
    value clamped to [0, 1], normalised over the terms; the spring itself
    is never clamped (R4.10).
    - Under overshoot the blend holds still while a weight is beyond the
      range (pinned at 0 or 1) and then moves back into range as the
      spring returns. Settlement is decided from the springs, not from the
      pinned output: frames keep coming while a spring is beyond the range
      or moving.
    - **Retargeting while a weight is clipped** rebases onto what is
      displayed: each weight's position becomes its displayed, normalised
      weight, and its velocity the displayed velocity (0 for a pinned
      weight); a weight pinned at 0 is dropped. The display is continuous
      in position and in velocity, and the invisible excess of a pinned
      spring is discarded, so repeated retargets cannot accumulate hidden
      state.
    - **Bounded** (N3): a leaving term below a quarter step of influence is
      dropped; past 8 terms the oldest freeze into one snapshot term.
      Repeated gradients in an animated snapshot share one weight. When a
      257th distinct gradient enters, one of the two lightest takes their
      combined weight. The choice minimises accumulated colour error at
      sample points over three reference sizes. Equal errors break in
      proportion to the two weights, reproducibly per animation. Each
      approximation changes a unit-range premultiplied channel by at most
      1/256 at any point. The retained gradients resolve at the draw size. A
      renderer rasterises a snapshot once — one texel per device pixel of
      the gradient box at its first draw, however large the box,
      premultiplied, rounded to half floats (`Rgba16Float` on the GPU) — in
      tiles of 256 texels made when first sampled, so only what shows costs
      anything; the GPU uploads, per draw, the texels it samples. Tiles
      follow the textures' rule (`TextureCache`, Memory): a tile nothing
      sampled throughout a frame is freed at the frame boundary after it
      (a `present` or a screenshot), and rasterised again, the same bytes,
      when sampled again. (Frame boundaries are counted per store: a
      store ages the snapshots its renderers drew, so with two renderers
      drawing one snapshot a tile can go sooner, never wrongly, and one
      renderer's frames never age another's snapshots.) It is
      sampled bilinearly afterwards, stretched over the box as it is: a
      resize rescales it. Only a change of the display's scale factor
      rasterises it again.
  - **Rendering**: a cross-fade is the per-pixel weighted sum of its
    terms' premultiplied colours, before the single dither and
    quantisation, in the storage encoding (gamma-encoded sRGB with
    `web-colors`). Both backends sum terms outside, sub-pixels inside; the
    shader takes up to 8 terms, each term's header and segments in the
    frame's store, and the snapshot as a texture.

## Invalidation

A changed paint tells the enclosing layers only the union of where it was
painted and where it will be, in the innermost layer's own layout space:
each draw into a layer's texture records the map from the drawing's space
into that layer's (the layer's origin, from the frame it draws in, inverted
and composed with the renderer's transformation: every scroll, translation
and transformation between included) and the region painted there. With
no map known (a fill never drawn into a layer), the layers around are
invalidated whole. The innermost layer's perspective is left out, as it
applies to members only. A tiled layer re-records only the tiles under it.

A removed fill invalidates its own region too, with no application
invalidation: the widget's state remembers the layer it is baked into,
and the region of its latest draw (in that layer's space, as above;
everything when not known) — the one record a change and a removal both
read, so a fill removed the frame after it moved tells the place it moved
to — and when the state is dropped (the fill is gone from the content) it
tells that layer. The layer's own update then
tells the layers around it, as for any change. The differential harness
removes fills without invalidating (it found the stale pixels before this
existed: seed 31).

## Evidence

- Arithmetic unit tests against the drafts' own worked examples (fix-up,
  line length, extents, degenerate radials, repeating, hints, conversions,
  hue methods, missing components).
- `texture_cache/tests/gradients.rs`: the shader against the CPU model in
  each backend's own storage (D62, takeover 36: on `wgpu` the same
  renderer drawing through the CPU's raster; tiny-skia is that model in
  sRGB-encoded storage).
- `texture_cache/tests/gradient_storage.rs` (D68): every 8-bit level and
  every alpha level stored as such, near-black and translucent ramps
  within rounding of the reference (undithered: the reference rounded, to
  0.03 of a level at a near tie; dithered: within 1.5 levels), the noise's
  zero mean, partitions, the CPU raster's hand-off to the shader.
- `texture_cache/tests/gradient_evidence.rs`: each backend against the
  `f64` reference AS STORED, per case class (D73, takeover 37). The
  reference's pixel is the box filter of the point colour times the shape,
  with the shape's coverage analytic (`gradient_reference::exact`: each
  column integrated over the exact `y` interval the rounded rectangle
  covers, its corner arcs solved in closed form; adaptive Gauss–Kronrod
  split at the shape's and the stops' curves), then stored by
  `gradient_reference::storage` — the declared 8-bit contract above, typed
  independently of `paint.rs` — for the backend's target (`Srgb` on
  `wgpu`: colour encoded, alpha linear, the cap in linear light; `Encoded`
  on tiny-skia), taken over the reference's demonstrated error bound
  (`1e-8`: every pixel, integrated to an estimate of `1e-12`, moves by at
  most `5.5e-10` recomputed at `1e-13`; the integrator's own estimate is
  NOT a bound — at `1e-10` a pixel moved `3.9e-9` — because the colour
  conversions have kinks no breakpoint marks). The targets are held in STORED LEVELS (colour and alpha,
  read over a transparent target); the displayed bytes over black and
  white are checked to be exactly that store composited (either neighbour
  of the exact value). What storing itself costs against the continuous
  ideal — on `wgpu` up to 6.3 displayed steps in these cases (Intel,
  takeover 37: a corner pixel whose alpha is under half a level stores
  nothing where the ideal shows encode(0.002)), and up to 12.7 possible,
  one linear alpha level near opaque over white — is reported apart, not
  counted as the implementation's error. Two `wgpu` classes still miss
  their targets there (Discontinuous 4, CornerDiscontinuity 5: the shared
  footprint model's error at hard edges, ~0.001–0.005 linear, magnified by
  the encode near black; D89). Cross-fades are held to the reference's
  cross-fade (`gradient_reference::mix`) the same way. Alpha under half a
  level, dithered and not, is checked to store exactly as the reference
  (`gradient_storage.rs`).
- The differential harness's gradient leaves (fills added, replaced and
  removed with no application invalidation).
- `animate/src/gradient/motion_tests.rs` and the `structured` tests in
  `values/length_percentage.rs`: correspondence, velocity continuity,
  exact removal, bounds, the discrete timeline at uneven frame steps, the
  clipped-weight rebase (200 retargets), snapshots, hue methods.

Measured 2026-11-25 (largest difference from the `f64` reference, 8-bit
steps, per case class; target in brackets). Every adapter is Vulkan,
selected with `VK_ICD_FILENAMES`:

| Class | target | CPU | RTX 3050 | Iris Xe | llvmpipe |
|---|---|---|---|---|---|
| Smooth | 1 | 1 | 1 | 1 | 1 |
| Polar | 2 | 1 | 1 | 1 | 1 |
| Discontinuous | 2 | 1 | 1 | 1 | 1 |
| Centre | 3 | 1 | 1 | 1 | 1 |
| Minified | 1 | 1 | 1 | 1 | 1 |
| Corners | 2 | 1 | 1 | 1 | 1 |
| CornerDiscontinuity | 2 | 1 | 1 | 1 | 1 |
| CornerMinified | 2 | 1 | 1 | 1 | 1 |

The corner classes re-measured 2026-11-26 after round 7's exact corner
coverage (step 10), which changes pixels near every corner: the same
maxima on every adapter, with more bytes exact (share of exact bytes,
before → after; the RTX 3050 is also the default adapter iced's headless
`wgpu` renderer picks here, high-performance, and gave identical tallies
selected either way; the Iris Xe and llvmpipe columns are after only):

| Class | CPU | RTX 3050 | Iris Xe | llvmpipe |
|---|---|---|---|---|
| Corners | 0.9442 → 0.9498 | 0.9443 → 0.9499 | 0.9499 | 0.9498 |
| CornerDiscontinuity | 0.9620 → 0.9690 | 0.9620 → 0.9690 | 0.9690 | 0.9690 |
| CornerMinified | 0.8542 → 0.8542 | 0.8358 → 0.8358 | 0.8358 | 0.8517 |

CornerMinified was 5 with 4×4 edge sub-pixels; the adaptive split brought
it to 1. Polar was 2 until round 4 cut stop pairs where the decoded colour
turns sharply (`filter::split`). CPU against GPU (`gradients.rs`): at most 1 undithered and 2
dithered on the RTX 3050 and the Iris Xe, 1 and 1 on llvmpipe;
cross-fades byte-identical and snapshots at most 1 on all three; the
texture store byte-identical to the buffer store; the CPU fallback the
software path's bytes. On all three: extreme inputs at most 1 (400 drawn,
94 past the shader's range), the default random resizes at most 1 (0 on
llvmpipe), vanishing lines at their limits, a shrunk snapshot within the
texture limit, and a moved-then-removed fill cleared.
