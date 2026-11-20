# 3D transforms

CSS Transforms 2 on top of the 2D design in `affine-transforms.md`, which
still holds for every 2D placement: a matrix that is exactly a 2D one is kept
as an `Affine`, and 2D lists keep 2D arithmetic bit for bit.

Status: the backend-free arithmetic, transitions and context geometry, and
compositing a single flat 3D composite on both backends, are done. The
`Layer` and retained-scene refactor of `Cached` and preserve-3d contexts drawn
with multisample coverage (`docs` of that design: the item-2 plan) are not yet
implemented: a 3D `Cached` today is always drawn flat, its plane projected
into the space it is laid out in.

## Arithmetic (`animate/src/transform/`)

- `matrix3d.rs`: `Matrix3d`, CSS `matrix3d()`, column-major, y down, z
  towards the viewer. Constructors are §16's matrices exactly (`rotate3d`
  from `sin(α/2)cos(α/2)` and `sin²(α/2)`; an axis that cannot be normalised
  is no rotation; `perspective` clamps below 1 px and `None` is the
  identity). Products, determinants and inverses in `f64`; `inverse` narrows
  with `Affine::inverse`'s check. `is_2d` is CSS's exact "2D matrix";
  `to_affine` is `Some` only then — the lossless contract `Transform`,
  `TransformFunction` and `TransformList` share. `flatten` is the plane as
  drawn (a `Homography`); `flattened` zeroes the depth output, CSS's
  `transform-style: flat` composed into a parent.
- Backface: §10's `m33` test is insufficient (its own issue #917). A box's
  front faces the viewer when `(M⁻¹)₃₃ > 0`, i.e. `cof₃₃(M)·det(M) > 0`, with
  the eye at infinity along `+z` after the perspective division: §10 for a
  rotation, a 2D mirror stays visible, off-axis perspective is judged as
  drawn. `det = 0` falls back to the spec's `m33`.
- `homography.rs`: `Homography`, 3×3 by rows over `(x, y, w)`. `map_point`
  has no image for `w ≤ 0` (§4.2). `inverse` is the true inverse, not one up
  to scale, so the sign of its `w` says whether a point's preimage is in
  front of the eye. `clip_quad` cuts at `w = NEAR_W · max w⁺` (1e-6 of the
  largest *positive* corner `w`, so corners behind the eye never lift the
  cut above what is in front of it), by one routine, `clip_near`, shared by
  `clip_quad`, `bounds_of` and the scene: homogeneous Sutherland–Hodgman
  before any division (3–5 vertices), each new vertex placed from the
  endpoint of its edge nearer the plane (`t = (near − w_n)/(w_f − w_n)` in
  `f64`) and given exactly `w = near` — interpolating `w` from a far corner
  deep behind the eye would cancel it to zero and send the vertex to
  infinity. That cut is the one near-plane condition (`near_cut`,
  `is_in_front`): `to_local`, the `Cached` pointer and both samplers apply
  it, so a pixel is drawn exactly when the hit test finds a point under it.
  It is judged on the screen's side, as a renderer judges a pixel: the
  true inverse's `w` at a screen point is `1/w` of the point it finds, so
  the point is in front exactly when that `w` is positive and at most
  `1/near_cut`. Measuring `w` itself from the point found would not do:
  near the cut it is a millionth of its largest, and the point, rounded to
  `f32`, leaves it with a few percent of error (review 5 found the cut
  off by 4% this way). The samplers draw the rectangle round the clipped
  polygon (`bounds_of`), and the per-pixel test removes what of it lies
  past the cut: as `0 < w' ≤ 1/near` bounds a strip linear in device
  coordinates, the pixels kept are exactly the clipped polygon's —
  equivalent to rasterising the polygon, with no polygon primitive on
  either backend. Relative, as is the singularity test of
  `inverse` (the determinant measured with the `w` row scaled to at most
  one) and of `Matrix3d::is_singular` (the bottom row likewise): a
  homogeneous matrix scaled by any positive factor is the same map. Both
  reduce to item 1's tests for a `w` row of `(0, 0, 1)`.
  `jacobian_at` is the per-pixel Jacobian the one-device-pixel ramps will be
  measured with under perspective. `affine_approximation` returns the affine
  map agreeing at the centre and a rigorous upper bound on the deviation
  over the extent (each factor of the error takes its extreme at a corner),
  plus the rounding of drawing either map from `f32` — the affine map's
  coefficients narrowed and evaluated there, the projective one evaluated
  there — bounded by `4ε₃₂` times the sums of the magnitudes of their terms,
  which cancellation far from the origin makes far larger than any result:
  the 1/64 device-pixel rule can only err towards the exact projective path.
  `normalised` scales a homography so its `w` row is at most one in size;
  `Matrix3d::flatten` returns it so, and the wgpu upload normalises the
  projection and mask again after the device-space compositions. Every
  positive multiple of a homogeneous matrix is the same map, and this keeps
  the shader's per-pixel gradient (which squares `w`) within `f32` for a
  matrix scaled by `1e-20` or `1e20`. A `w` row of `(0, 0, 1)` is left
  exact.
- `decompose3d.rs`: `Decomposed3d` and `Quaternion`, §13.1 transcribed in
  `f64`, the spec's `matrix[i][j]` read as column `i`, row `j` (its
  `translate[i] = matrix[3][i]`). Three deviations, each found by a test:
  - §13.1.3's `rotationMatrix[i][j]` is read as row `i`, column `j`; read
    like `matrix`, it builds the transpose of the rotation §13.1.1's
    quaternion was taken from and recomposition undoes every turn.
  - §13.1.3 reuses one temporary matrix for its three skews and clears only
    the entry of the step before; with an XZ skew of zero the YZ shear
    survives into the XY step and is applied twice. Each step starts from
    the identity.
  - §13.1.1 takes each quaternion component's size from the diagonal and
    its sign from the antisymmetric part, which is zero at an exact half
    turn: a turn about (1, −1, 0) came back about (1, 1, 0). Shepperd's
    extraction (largest component from the diagonal, the others from the
    off-diagonal sums and differences) is the same quaternion wherever the
    spec's is defined; it is normalised to the spec's `w ≥ 0`, and at
    `w = 0` the first non-zero component is made positive.

  A recomposed matrix is the original divided by `m44` (§13.1.1 normalises
  first): the same projective map. The slerp is §13.1.2's, without a
  shortest-arc flip, its ends normalised first (they are rotations: a
  quaternion rounded off unit length, or `q` against `−q`, must blend as the
  rotation it is), then evaluated as `a·cos tθ + v·sin tθ` with `v` the unit
  component of `b` orthogonal to `a`, taken as `Σⱼ aⱼ(aⱼbᵢ − aᵢbⱼ)` (its terms
  cancel exactly when `b = ±a`, and it is otherwise the true orthogonal part
  however small), and `θ = atan2(|v|, a·b)`: algebraically the spec's
  formula, stable near both ends, continuous everywhere but at exactly
  opposite ends, with no cut-off. Only exactly parallel or opposite ends
  (the spec's `|dot| = 1`) return `a`. Specified behaviour, kept: two half
  turns that differ only by rounding can get quaternions just short of
  opposite under §13.1.1's `w ≥ 0`, and §13.1.2 (no flip) then takes the
  long arc between them — a whole turn, through a half turn away from both
  at the midpoint (`nearly_equal_half_turns_take_the_specified_long_arc`
  asserts that trajectory). The short path is offered only by name,
  `Quaternion::slerp_shortest`. Recomposition normalises the
  quaternion too: §16's rotation matrix assumes a unit one. `slerp_shortest` is the
  general-purpose alternative.
- `function.rs`: the 3D `TransformFunction`s. `pair` implements §14: same
  name numerically; shared primitive through the 2D one when both are 2D,
  the 3D one otherwise; `matrix`, `matrix3d`, `perspective`, and `rotate3d`
  about two different normalised axes with both angles non-zero, pair as
  matrices and matching goes on. `TransformOrigin` has a depth `z` and is
  five components.
- `list.rs`: `TransformList` is the authored value. `interpolate_at(to, t,
  reference)` keeps matched functions as functions (percentages, whole
  turns) and blends a matrix pair, or the mismatched remainder resolved
  against `reference`, by 2D decomposition when both are 2D matrices and 3D
  otherwise, into one `matrix`/`matrix3d`. The private `Relative` closed form
  of item 1 is gone: with perspective, a percentage translation makes the
  decomposition a non-linear function of the box size, so no closed form
  survives a blend; a blend is instead resolved per sample, against the box
  it is drawn in.
- `pose.rs`: transitions. `Motion::transform` keeps a progress track and
  `TransformEnds { from: Start, to, run, rest }` in an `ArcSwap` — `rest`,
  the progress the run comes to rest at, published with its ends, so a
  target read needs no progress and can never pair new ends with another
  run's — built by the
  same `ended_track` helper (one lock protocol) as `Motion::transition`.
  The handle reads a `TransformPose`; `resolve(reference)` blends. On a
  retarget, the pose at the interruption becomes the new start (a list:
  matched prefix as functions, remainder resolved) and the history is
  dropped; if that needs a box nobody gave (`transform_in` gives one), the
  interrupted ends wait as a `Pending` holding a once-cell for its snapshot,
  shared by every handle, pose (saved or cloned) and later run that starts
  from it: the first resolve fills it, and every reader — even one that
  outlives the run, past later retargets — reads that one snapshot. An
  interruption of a run whose start is still pending resolves that start
  first, from its cell or against the box `transform_in` gives; with no box
  and an empty cell it keeps the pending start: that run was never drawn. Resize contract: an interrupted transition starts from its resolved
  pose at interruption; its new authored target continues to resolve
  against the current reference box.
- `scene.rs`: a 3D rendering context's geometry. `order` builds a BSP in
  `f64` in post-projective space (after near-plane clipping; projective maps
  keep planes planar and put the eye at infinity along `+z`). A splitter is
  its polygon's plane about the polygon's own centre, and a point counts as
  on it within a bound on the rounding of that evaluation,
  `16ε·(Σ|n_k|(|p_k| + |c_k|) + |p − c|₁)` — a generous margin on the
  evaluation's rounding, an estimate rather than a proof (it does not model
  the normal's own error for a very thin polygon): coordinates count along
  the normal only, so translating a context across the screen never turns
  into depth tolerance. Planes are inserted in
  painting order so coplanar planes keep it, and returns convex fragments
  back to front with each edge tagged `Original`, `Near` or `Split` (both
  pieces of a split share the cut vertices exactly). `order` and
  `front_most` take the device scale (device pixels per unit of the space
  the context is drawn into). Visibility is a property of a *source plane*,
  judged once, before the BSP: `Plane::draws` holds when the plane is
  shown (not a hidden back facing the viewer), part of it is in front of
  the near cut, its clipped projected corners are finite in `f32`, and it
  is at least `THINNEST` = 1/64 *device* pixel across, the composites' 1/64
  device px policy. Thickness is twice the area over the diameter
  (greatest vertex distance), which for a convex polygon lies between its
  true width `w` and `2w`: a plane rejected is truly thinner than the
  bound, one kept is at least half of it. A plane that does not draw never
  enters the BSP, as content or as a splitter, so it cannot cut the planes
  that do (review 6: 199 edge-on planes otherwise sliced a 1×100 card into
  pieces each below the bound, and per-piece filtering erased the card).
  Every piece a split leaves of a plane that draws is kept, however thin:
  the pieces tile the plane exactly along shared split edges, which M4's
  drawing relies on. Thin pieces are only a containment matter:
  `Fragment::contains` refuses a fragment with a non-finite vertex or zero
  area (where the sign test would accept a whole line), and otherwise
  tests the piece's own outline. `front_most`
  is the hit test and is `order`'s answer by construction: the plane of
  the last fragment drawn over the point (`Fragment::contains`, one `f64`
  containment rule) whose plane can invert the point; a fragment whose
  inversion fails is passed over, never the end of the search. So hit
  testing and drawing share one geometry, one
  depth comparison (the ordering's, in `f64`) and one rule for ties; the
  point of the box comes from the plane's own inverse, in `f64`. A property
  test over random scenes, with slivers in front of the eye whose `w`
  spans 1e-8 to 1e8 against corners deep behind it, an exactly edge-on
  plane and a plane whose corners overflow `f32`, asserts both. A second
  (`planes_that_draw_nothing_change_nothing`) scatters planes that cannot
  draw — edge on, behind the eye, of no size, a hidden back, past `f32` —
  through random scenes and asserts that `order`'s fragments and
  `front_most`'s answers are unchanged, and that each drawing plane's
  fragments tile its clipped projected polygon (summed area equal within
  1e-4 relative + 0.05).

## Compositing one flat 3D composite (`texture_cache/src/`)

- `cached.rs`: `placement` is the 4×4 effective transform (2D lists keep
  `Affine` arithmetic; a 3D list goes through `Matrix3d`, about the origin's
  `x`, `y` and `z`). `flat_map` is its plane drawn flat, reduced to the
  affine approximation when `geometry::nearly_affine` (the rigorous bound,
  ≤ 1/64 device px) allows; drawing, the pointer (`content_cursor` through
  `geometry::map_cursor_through`), rest detection and overlays all read it.
  Under perspective the pointer reaches the content only where
  `is_in_front` holds over the quad actually drawn (`drawn_quad`: the
  padded texture of `projective_geometry`, carried by a morph's frame), the
  rectangle the renderer cuts on.
  Whether it may be drawn as an affine map is judged over the extent
  actually drawn (`drawn_extent`: the padded texture, and a morph's frame,
  which may reach far outside the layout box, plus a pixel for the layout
  snap), so a morph that grows the picture is never drawn unforeshortened.
  An affine `flat_map` takes item 1's path unchanged; a projective one
  `draw_projective`: never live, never snapped, `Snap` as one bilinear tap,
  the clip from the near-clipped quad (`geometry::projective_clip`), the
  in-place fallback under the affine stand-in (none when part of the box is
  behind the eye), a morph composed into the 4×4.
- `renderer.rs`: `Placed` and `Glass` hold `Homography`s; when every map is
  affine they compute exactly as before. Under perspective each carries a
  `w_limit` (`1/near_cut` of its map over the quad it draws, `0` when
  affine), which `Resample`, `Pane`, `Projection` (`drawn.w`, divided by the
  normalisation's scale) and `Mask` (`mask_u.w`) apply per pixel through
  `within_cut`, the same test in Rust and WGSL. `Source::placement` (`record.rs`)
  is a `Homography`, so glass reads a source drawn under perspective, and a
  pane under perspective is cut in its own frame. `UNPLACED` is the zero map,
  which has no point in front of the eye.
- wgpu, `composite.rs` + `shader/composite.wgsl`: `Projection` gains a `w`
  row and `Mask::to_shape` is a homography (`Params` 192 → 240 bytes:
  `project_w`, `mask_w`, `drawn`). The fragment divides (perspective-correct
  by construction) and draws nothing where `w ≤ 0`. When either map is
  projective (`drawn.z`), the edge ramp's device-pixels-per-unit and the
  mask's Jacobian are measured per pixel by the quotient rule and `uv`'s
  change per device pixel (`drawn.xy`); otherwise the uniforms are used, and
  an affine composite divides by exactly one.
- tiny-skia, `resample.rs`: `Resample::to_local` and `Pane::to_shape` are
  `Homography`s. An affine one is converted back exactly and runs the old
  loop; a projective one divides per pixel, skips points behind the eye, and
  measures edge and corner ramps through `geometry::jacobian` per pixel. The
  resample key holds all nine values.

## Animation storage (`animate/src/value.rs`, `engine.rs`)

`Animatable` reads and writes slices with any `COMPONENTS`, and every value
is one track: one timeline, phase, delay and repeat cycle, with a spring
(and so a velocity) per component. Its components are `Slots`
(`animate/src/slots.rs`): inline up to `INLINE_COMPONENTS` (4), so the
values this crate animates allocate nothing, on the heap beyond; the
published atomics likewise (`AtomicSlots`). A read gathers the components on
the stack (up to 16). Retargets, presence, settling, tiers and collection
are per value by construction; a randomised property test (entrances,
exits, partial retargets, alternating repeated plays, eases and springs,
delays) checks that components with identical histories stay identical at
every frame and that presence follows the engine's documented phases.

A key reused with a value of another shape (number of components) or kind
(transition progress against a plain track) is checked before its track is
touched (`reuse_mismatch`): a programming error, so a debug assertion and an
error in the log; in release the key is given a fresh track of the new
shape — old handles keep reading the old, self-consistent track — and
`Motion::get` of the other type finds nothing. Release-mode tests cover
`to`, `enter`, `retire`, `play`, `get`, `transition` and `transform`.

## Tests

`texture_cache/tests/transform3d.rs` renders on tiny-skia: a perspective
card whose near edge grows and far edge shrinks, perspective-correct
sampling (the halves' boundary stays at the turn's centre, not half way
between the drawn edges), the cut at the eye's plane, the pointer through
perspective, `rotateX` without perspective equal to `scale(1, 0.5)`, and
extreme placements. Its `gpu` module runs them on wgpu with a parity check
(within 8 levels per channel, Bilinear and Catmull-Rom).

Unit tests in each module (§16 matrices, perspective, inverse and singular
cases, flattening, backface rules including off-axis perspective, the §4.2
cut and its 3/4/5-vertex polygons, Jacobian against finite differences, the
affine bound against dense sampling, decomposition round trips over 206
seeded matrices, slerp ends, robustness and arcs, §14 pairing, transform
transitions with deferred snapshots, lanes, scene order against hit test,
extreme values).
