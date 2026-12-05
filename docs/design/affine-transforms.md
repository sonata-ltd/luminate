# 2D affine transforms on composites

The public API is `Cached::transform(TransformList)` and
`Cached::transform_origin(TransformOrigin)`, animated with
`Motion::transition`. The arithmetic lives in `iced_animate::transform`, which
depends on nothing but `iced_core`, so a host that does not render through
`iced_texture_cache` can still place and hit-test transformed boxes with the
maps the compositor uses. `iced_texture_cache::transform` re-exports it.

## Arithmetic (`animate/src/transform/`)

- `affine.rs`: `Affine`, CSS `matrix(a, b, c, d, e, f)`, y down, so a
  positive rotation is clockwise. `outer * inner` applies `inner` first;
  `then` reads in application order; `around(origin)` is `T(o)·M·T(−o)`.
  `inverse` is `None` below a determinant of `1e-8` (the square of the old
  `Cached::scale` threshold); the determinant and the inverse are computed
  in `f64`, and an inverse that does not survive narrowing to `f32` (its
  determinant no longer the reciprocal) is `None` too. `to_local`/`hits`
  are the hit test. `is_translation`, `is_axis_aligned` and
  `to_transformation` are exact; `deviation_from(other, rect)` (the farthest
  corner) is how a caller asks whether a simpler map is close enough over
  given content. Neither it nor `bounds_of` lets a NaN through a
  `f32::max`/`min` fold: a corner that overflows makes the deviation
  infinite and the bounds NaN, and callers check. `decompose` reads the
  mirror from the `f64` determinant.
- `function.rs`: `TransformFunction`, `Offset` (`px + fraction × side`, kept
  unresolved) and `TransformOrigin` (centre by default, `Animatable`).
- `list.rs`: `TransformList`, interpolated by CSS Transforms 1 §9: pad the
  shorter list with identity functions of the longer one's names; interpolate
  pairs with the same name or primitive (§10: `translate*` → `translate`,
  `scale*` → `scale`; two matrices blend by decomposition and matching goes
  on); from the first mismatch, multiply each remainder into one matrix and
  blend those (§11.2). When any matrix to be decomposed is singular the
  whole list animates discretely, flipping at `t = 0.5` (§9), prefix and
  all.
  A blended remainder is a private `Relative` map, `L·x + px + F·size`,
  closed under composition, so percentages survive the blend exactly and an
  interrupted transition never deepens the list.
- `decompose.rs`: `Decomposed`, §11.2.1 unmatrix and §11.2.2 interpolation as
  written. Recomposition places the translation as unmatrix read it
  (`T · residual · R · S`); §11.2.3's pseudo-code multiplies the translation
  by the residual, which does not invert §11.2.1 for a skewed matrix. The
  two agree whenever the residual is the identity.
- `map.rs`: `Transform`, the placement a composite is drawn under. Only
  affine today; kept apart from `Affine` so a 4×4 form can be added without
  breaking renderers (its `map_point` already returns an `Option`).

## Animation (`animate/src/engine.rs`, `animate/src/value.rs`)

Tracks stay at four components. `Motion::transition` keeps a one-component
progress track per key (marked as such, so reusing the key for a plain
track, or the other way round, is reported) and the two ends in an
`Arc<ArcSwap<Segment<T>>>` (engine field `segments`, collected with the
track). The track and its ends are created under both engine locks at once,
so concurrent first declarations share one pair. A new target stores
`(current value, target, rest)` tagged with the progress track's next run
number — `rest` is the blend at the progress the new run comes to rest at,
computed by the track itself (`to`, or `from` after an even number of
alternating runs), which is what `Anim::target` reads —
and restarts the progress at 0, all under the track's lock
(`Track::restart_with`); the run number is published after the run's first
value. A read loads the run, then the progress, then the ends, and when the
ends are newer than the run it read returns their `from`, so even a reader
on another thread never pairs new ends with old progress. `Anim<T>` reads
need only `T: Clone`; `Live` keeps a `fn` pointer to `Animatable::read`
instead of a bound, and `Derived` projections are handed the track itself.

## Composite (`texture_cache/src/`)

- `geometry.rs`: `effective_transform` is
  `translate · T(origin) · scale · list · T(−origin)`, resolved against the
  layout bounds; with no list it equals the old translate-and-centred-scale
  (tested on a grid). Also `map_cursor` (inverse; singular → `Unavailable`),
  `snap_transform`, `composite_clip` (bounds of the quad, grown a pixel when
  rotated), `closest_transformation` and `edge_scale`.
- `cached.rs`: the map is applied whole. Whether a map counts as a simpler
  one is measured in device pixels over the content it places
  (`geometry::nearly_axis_aligned`, `nearly_translation`, `expressible`: at
  most 1/64 px of deviation anywhere over the bounds, at the renderer's scale
  factor — inherited ancestor scales are not known to a widget), never by a
  coefficient epsilon: a skew of 0.000 09 moves a 16 000 px layer's ends by
  1.44 px. Snapping only when nearly axis-aligned, auto snapping only for a
  near translation; `Snap` off the axes composites with one bilinear tap
  (on the software backend nearest is chosen on the same test over the
  device map); live drawing only when iced can express the map to within the
  tolerance, under that transformation, with the pointer mapped through what
  is drawn. Native overlays receive the projected layout position of the widget
  that owns them, including offsets inside ordinary rows, columns and scrollables.
  iced uses the native control and popup sizes to choose the menu side and fit
  it into the window. A partially clipped control can anchor to its visible
  edge. iced exposes a layout and a translation to overlay factories. Custom
  factories that use private coordinates (such as a saved cursor) or clamp a
  hidden anchor into view control that placement themselves. Custom containers
  that move children must expose the scroll offset or a draw report and traverse
  those layout nodes in `operate` for their offsets to be projected. A singular map
  draws nothing. `effective_transform` keeps a `Cached::scale` a hair off one
  as a scale. Exactly-axis-aligned stays exact where over-approximating is
  free: `composite_clip` grows the clip for any slant at all. Content too large for a texture is drawn in place under
  `closest_transformation` (same centre and area, upright), with a warning,
  and the pointer goes back through that same map, morph or warp included
  (`InPlace::map`), inside the morph's crop; it is culled and clipped by
  that upright
  picture (`InPlace` in `cached.rs`), so culling before the record keeps anything
  either picture reaches. A rotated morph is cropped by its mask.
- `record.rs`: `Composite` (`#[non_exhaustive]`, builder) carries
  `transform: Transform`; `draw_cached` has one path per backend. Every
  composite records its placement as a full affine map from the texture's
  normalised coordinates to the screen (`Source::placement`), composed
  through nested recordings, so `Frosted` reads a rotated, skewed or
  mirrored source as drawn. `draw_frosted` takes the pane's `Transform`.
- `renderer.rs`: `Placed` computes, from the inherited transformations, the
  composite's map to device pixels, its inverse, and the device rectangle the
  quad covers, always grown by a pixel for the outer half of the edge ramp
  (a fractional axis-aligned edge needs it as much as a slanted one). `Glass`
  does the same for a pane of frosted glass: device pixels back into the
  pane's frame and into the source's normalised coordinates, over where the
  two overlap.

  **Finiteness.** Coefficients can be finite while what they produce is
  not: `scale(1e20, 2e20)` has an area past `f32::MAX`. Nothing non-finite
  may reach a backend, so every handoff is checked, and a composite that
  fails draws nothing (as a collapsed one does): `Placed`, `Glass`,
  `composite_clip`, `MorphFrame::clip`, the in-place fallback, the live
  transformation (`expressible`), the caller's `clip`, the software image's
  rectangle, and on wgpu every uniform (`CompositePrimitive::is_finite`).
  `closest_transformation` computes the fallback scale in `f64` and returns
  `None` rather than a non-finite transformation. On wgpu a primitive is
  drawn over only what the clip lets through (`visible`), since `iced_wgpu`
  sets the render pass viewport to its bounds and wgpu refuses one past the
  texture limit, which a large enough finite composite reaches. Safe as they
  stand: products in `list.rs`/`function.rs` (a non-finite result makes the
  map singular, which draws nothing), `edge_scale` (a zero length only for a
  singular map), and the resampler's texel arithmetic (saturating casts,
  clamped indices).
- wgpu, `composite.rs` + `shader/composite.wgsl`: the primitive is drawn over
  that rectangle with no iced transformation. `Projection` (two `vec4`s)
  maps the primitive's uv to the texture's through the inverse;
  `edge_coverage` ramps the quad's edges across one device pixel, exactly per
  axis. The mask has its own affine map from the primitive's uv
  (`mask_u`/`mask_v`, in place of the old `origin`/`drawn` and texture
  window): a composite's runs through the projection to its content, a
  pane's into the pane's own frame, where its straight edges are cut too
  (`mask_edges`, in the old `scale` slot). Its distances are measured on
  screen through the device→shape Jacobian `J` (`mask_j`, `Params` 176 →
  192 bytes): inside, the largest of the four sides' signed distances, each
  divided by `|Jᵀn|` for its own normal (exact for any affine map; picking
  the side nearest in layout units is wrong under a stretch); outside, the
  distance on screen to the nearest side or vertex, through `J⁻¹`; an arc's
  along its own normal (exact for a circle, first order for the ellipse a
  stretch makes). It needs only the Jacobian at the pixel, so it carries
  over to a per-pixel projective Jacobian, and to a clip-path `inset()`.
  `geometry::rounded_coverage` is the same on the CPU. The genie still sizes
  its frame by the narrower axis scale. `reconstruct` is unchanged.
- tiny-skia, `resample.rs`: the same arithmetic on the CPU — bilinear,
  nearest, and Catmull-Rom with the shader's integer-phase shortcuts and
  clamping — into a raster of the covered device pixels, drawn by
  `iced_tiny_skia` one texel per device pixel. `TinySkiaCacheStore`
  `handle_resampled` keeps one resample per texture, so a resting composite
  is resampled once and a moving one once per frame. The genie keeps its
  documented affine stand-in, composed into the map. Frosted glass is
  resampled the same way from the blurred derivative, through the inverse
  of the source's placement, and cut by a `resample::Pane` in the pane's
  frame; one resample per derivative is kept.

## Tests

Unit tests next to each module (CSS examples, decomposition round trips,
short-way rotation, mirrors, whole-list discrete fallback, inverse and hit
test including overflowing determinants, the projection's corners, kernels,
edge ramps and pane cuts, the glass geometry, naga layout, and stress tests
of concurrent transition declarations and reads).
`texture_cache/tests/transform.rs` renders on tiny-skia: a quarter turn, a
skew, a mirror, anti-aliased edges under every filter, nested turns, the
origin, a collapsed map, hit-testing a turned button and resample reuse. Its
`gpu` module runs the same assertions on wgpu (ignored without an adapter)
and a parity check between the two backends. `tests/backend.rs` covers a
fractional axis-aligned edge and frosted glass over a turned source, and a
turned pane, on both backends with parity checks;
`tests/software_backend.rs` covers culling of oversized turned content.
