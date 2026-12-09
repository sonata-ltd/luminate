# 2D affine transforms on composites

The public API is `Layer::transform(TransformList)` and
`Layer::transform_origin(TransformOrigin)`, animated with `Motion::to` (or
`Motion::to_with` with an optional `Option<Size>` reference box). The
arithmetic lives in `iced_animate::transform`, which depends on nothing but
`iced_core`, so a host that does not render through `iced_texture_cache` can
still place and hit-test transformed boxes with the maps the compositor uses.
`iced_texture_cache::transform` re-exports it.

## Architecture summary

- **Widget & policy (`texture_cache/src/cached.rs`, `geometry.rs`):** `Layer`
  composites its recorded texture under CSS's effective transform
  `translate · T(origin) · scale · list · T(−origin)`, defaulting to
  `PixelSnap::LayoutOnly` (snapping the discrete layout origin while carrying
  smooth motion fractionally).
- **GPU compositing (`texture_cache/src/composite.rs`,
  `shader/composite.wgsl`, `shader/warp.wgsl`):** a single static composite
  pipeline draws directly inside `iced_wgpu`'s active render pass using
  hardware `wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING`. Reconstruction
  reads texels one by one (`textureLoad`) and weighs them in `f32`, as the
  CPU does: 4 loads for `Bilinear`, a 4×4 Catmull-Rom (collapsing to 8 (2×4)
  loads with one axis at integer phase, 1 at integer phase on both), the nearest
  texel for explicit `Snap`, and a single-texel copy for exact whole-texel
  placements. Not the hardware sampler, whose weights are rounded to a few
  bits of the normalised coordinate, so a layer drawn from tiles would not
  match itself drawn from one texture.
  Analytic 1-pixel edge anti-aliasing, rounded-corner masks, polygon clips,
  and inverse genie warps (`shader/warp.wgsl`) are evaluated per fragment.
- **CPU compositing (`texture_cache/src/resample.rs`):** mirrors the same
  reconstruction kernels, edge ramps, rounded-corner masks, and polygon clips
  on the CPU into a cached device-pixel raster drawn 1:1 by `iced_tiny_skia`.

## Arithmetic (`animate/src/transform/`)

- `affine.rs`: `Affine`, CSS `matrix(a, b, c, d, e, f)`, y down, so a
  positive rotation is clockwise. `outer * inner` applies `inner` first;
  `then` reads in application order; `around(origin)` is `T(o)·M·T(−o)`.
  `inverse` is `None` only when there is no inverse `f32` can hold: a
  determinant of exactly zero, a non-finite coefficient, or an inverse past
  `f32` (solved in `f64`, so `scale(1e20)` still inverts). However small, a
  map that can be undone is not singular (`is_singular`): `scale(1e-5)`
  still hit-tests and blends smoothly. `to_local`/`hits`
  are the hit test. `is_translation`, `is_axis_aligned` and
  `to_transformation` are exact; `deviation_from(other, rect)` (the farthest
  corner) is how a caller asks whether a simpler map is close enough over
  given content. Neither it nor `map_bounds` lets a NaN through a
  `f32::max`/`min` fold: a corner that overflows makes the deviation
  infinite, and `map_bounds` returns `None` where there are no bounds. `decompose` reads the
  mirror from the `f64` determinant.
- `function.rs`: `TransformFunction`, `Offset` (`px + fraction × side`, kept
  unresolved) and `TransformOrigin` (centre by default, `Animatable` with 5
  components including `z`).
- `list.rs`: `TransformList`, interpolated by CSS Transforms 1 §9 and
  Transforms 2 §13–14: pad the shorter list with identity functions of the
  longer one's names; interpolate pairs with the same name or primitive
  (§10: `translate*` → `translate`, `scale*` → `scale`; two matrices blend by
  decomposition and matching goes on); from the first mismatch, multiply each
  remainder into one matrix and blend those (§11.2 / 3D quaternion slerp).
  When any matrix to be decomposed is singular the whole list animates
  discretely, flipping at `t = 0.5` (§9), prefix and all.
- `decompose.rs`: `Decomposed`, §11.2.1 unmatrix and §11.2.2 interpolation as
  written. Recomposition places the translation as unmatrix read it
  (`T · residual · R · S`); §11.2.3's pseudo-code multiplies the translation
  by the residual, which does not invert §11.2.1 for a skewed matrix. The
  two agree whenever the residual is the identity.
- `map.rs`: `Transform`, the placement a composite is drawn under — holding
  either an exact 2D `Affine` or a projective 3×3 `Homography` (see
  `3d-transforms.md`).

## Animation (`animate/src/engine.rs`, `animate/src/value.rs`, `animate/src/transform/pose.rs`)

Tracks store up to `INLINE_COMPONENTS` (4) scalars inline with no heap
allocation and spill larger values onto the heap. `TransformList` implements
`Target`, so `Motion::to` / `Motion::to_with` drives a one-component progress
track per key (checked against key-reuse mismatches) and shares the two ends
behind a lock-free `Arc<ArcSwap<TransformEnds>>`, yielding an
`Anim<TransformPose>` that the widget resolves against its layout box.
Every animatable value implements the pure `iced_animate::Interpolate`
(`interpolate(&self, to, t, &InterpolateContext)`, the context carrying the
reference box and the colour interpolation); custom `Interpolate` types
animate the same way through `Motion::transition` and, as keyframes,
`Motion::animate`.

The track and its ends are created under both engine locks at once, so
concurrent first declarations share one pair. A new target publishes its new
ends tagged with the progress track's next run number — along with the resting
progress/value (`Anim::target`) — and restarts the progress at 0 under the
track's lock (`Track::restart_with`). A read loads the run, then the
progress, then the ends; if the ends are newer than the run it read, it
returns their `from`, so a concurrent reader never pairs new ends with an old
progress.

## Composite (`texture_cache/src/`)

- `geometry.rs`: `effective_transform` is
  `translate · T(origin) · scale · list · T(−origin)`, resolved against the
  layout bounds; with no list it equals a translate and centred scale. Also
  `map_cursor` (inverse; singular → `Unavailable`), `snap_transform`,
  `composite_clip` (bounds of the quad, grown a pixel when rotated),
  `closest_transformation` and `edge_scale`.
- `cached.rs`: `Layer` applies the map whole. Whether a map counts as a
  simpler one is measured in device pixels over the content it places
  (`geometry::nearly_axis_aligned`, `nearly_translation`, `expressible`: at
  most 1/64 px of deviation anywhere over the bounds, at the renderer's scale
  factor), never by a coefficient epsilon. Under the default
  `PixelSnap::LayoutOnly`, the discrete layout origin is snapped while smooth
  motion rides fractionally on top; `Auto` snaps only a near translation at
  rest; explicit `Snap` snaps geometry where possible and reads the nearest
  texel (while automatic `Snap` on software adapters reads bilinearly). Live
  drawing runs only when iced can express the map within tolerance. Native
  overlays receive the projected layout position of the widget that owns them
  via standard `Widget::operate` traversal (including offsets inside stock
  rows, columns and scrollables). A singular map draws nothing. Content too
  large for one texture is recorded in tiles (see `3d-transforms.md`). A
  rotated morph is cropped by its mask.
- `record.rs`: `Composite` (`#[non_exhaustive]`, builder) carries
  `transform: Transform`; `draw_cached` has one path per backend. Every
  composite records its placement as a map from the texture's normalised
  coordinates to the screen (`Source::placement`), composed through nested
  recordings, so `Frosted` reads a rotated, skewed or mirrored source as
  drawn. `draw_frosted` takes the pane's `Transform`.
- `renderer/placement.rs`: `Placed` computes, from the inherited transformations, the
  composite's map to device pixels, its inverse, and the device rectangle the
  quad covers, always grown by a pixel for the outer half of the edge ramp
  (a fractional axis-aligned edge needs it as much as a slanted one). `Glass`
  does the same for a pane of frosted glass: device pixels back into the
  pane's frame and into the source's normalised coordinates, over where the
  two overlap.

  **Finiteness.** Coefficients can be finite while what they produce is not:
  `scale(1e20, 2e20)` has an area past `f32::MAX`. Nothing non-finite may
  reach a backend, so every handoff is checked, and a composite that fails
  draws nothing (as a collapsed one does): `Placed`, `Glass`,
  `composite_clip`, `MorphFrame::clip`, the live transformation
  (`expressible`), the caller's `clip`, the software image's rectangle, and
  on wgpu every uniform (`CompositePrimitive::is_finite`). On wgpu a
  primitive is drawn over only what the clip lets through (`visible`),
  bounded to the device texture limit.
- wgpu (`composite.rs` + `shader/composite.wgsl` + `shader/warp.wgsl`): the
  primitive draws one oversized clip-space triangle directly in iced's active
  render pass with hardware `PREMULTIPLIED_ALPHA_BLENDING`. `Projection` maps
  device position (`@builtin(position)`) to texture `uv` through the inverse
  homography; `edge_coverage` ramps the quad's edges across one device pixel
  per axis. The rounded-corner mask has its own map (`mask_u`/`mask_v`/`mask_w`)
  and measures distances on screen through the device→shape Jacobian `J`
  (`mask_j` for affine, quotient rule per pixel under perspective): inside,
  the largest of the four sides' signed distances divided by `|Jᵀn|`;
  outside, the screen-space distance to the nearest side or vertex through
  `J⁻¹`; an arc's along its own normal. `geometry::rounded_coverage` mirrors
  this on the CPU. The inverse genie warp (`shader/warp.wgsl`) runs in
  content `uv` and rounds corners in device pixels. Reconstruction
  (`reconstruct_at`) reads texels with `textureLoad` and weighs them in
  `f32`: 4 for `Bilinear`, 16 (8 (2×4) on one aligned axis, 1 at integer
  phase) for `CatmullRom` with premultiplied clamping to prevent ringing from
  brightening the destination, nearest texel for explicit `Snap`, and a
  single-texel fast path for exact whole-texel copies.
- tiny-skia (`resample.rs`): the same arithmetic on the CPU — bilinear,
  nearest, and Catmull-Rom with integer-phase shortcuts and clamping — into a
  raster of the covered device pixels, drawn by `iced_tiny_skia` one texel
  per device pixel. `TinySkiaCacheStore` keeps one resample per texture, so a
  resting composite is resampled once and a moving one once per frame. The
  genie keeps its documented affine stand-in, composed into the map. Frosted
  glass is resampled the same way from the blurred derivative, through the
  inverse of the source's placement, and cut by `resample::Pane`.

## Tests

Unit tests next to each module (CSS examples, decomposition round trips,
short-way rotation, mirrors, whole-list discrete fallback, inverse and hit
test including overflowing determinants, projection corners, kernels, edge
ramps and pane cuts, glass geometry, naga shader layout, and stress tests of
concurrent transition declarations and reads).
`iced_texture_cache`'s transform suite renders on tiny-skia and wgpu
(ignored without an adapter): quarter turn, skew, mirror, anti-aliased edges
under every filter, nested turns, origin, collapsed map, hit-testing a turned
button, and resample reuse. The `backend` tests in `workspace_tests` cover
fractional axis-aligned edges and frosted glass over a turned source and
under a turned pane on both backends.
