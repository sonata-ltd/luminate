# 3D transforms

CSS Transforms 2 on top of the 2D design in `affine-transforms.md`, which
still holds for every 2D placement: a matrix that is exactly a 2D one is kept
as an `Affine`, and 2D lists keep 2D arithmetic bit for bit.

## Current architecture

- **Backend-free 3D arithmetic (`animate/src/transform/`):**
  - `matrix3d.rs`, `homography.rs`, `decompose3d.rs`, `function.rs`,
    `list.rs`, `pose.rs`: 4×4 CSS `matrix3d()` arithmetic, homogeneous
    near-plane clipping, 3D decomposition with quaternion slerp, and
    box-dependent `TransformPose` transitions driven by `Motion::to` /
    `Motion::to_with`.
  - `scene.rs`: back-to-front `f64` BSP ordering in post-projective space
    under a per-frame budget, with fragment edges tagged `Original`, `Near`
    or `Split`, and hit testing on the same geometry.
- **3D context renderer (`texture_cache/src/context.rs`, `context_gpu.rs`,
  `shader/context.wgsl`, `shader/warp.wgsl`):**
  - `context.rs`: `ContextPlane`, plane collection, ordering, rounded
    corners (elliptical, `Corners`), clips, opacity, hit testing and the
    tiny-skia rasteriser.
  - `context_gpu.rs` + `shader/context.wgsl`: one static shader module,
    compiled once per target format. Ordinary contexts draw their fragments
    directly inside `iced_wgpu`'s render pass with hardware premultiplied
    blending; retained offscreen and glass-group renders use the same module
    in one command submission (`Over`, `Glass`, `Blend`, and both group modes),
    with no blocking readback. Textures are read texel by texel (`textureLoad`)
    and filtered in `f32` (bilinear from 4 loads, Catmull-Rom from 16), so a
    plane drawn from tiles matches itself drawn from one texture.
- **Retained scene and culled discovery (`texture_cache/src/cached.rs`,
  `node/`, `clip.rs`, `discovery.rs`, `stack.rs`):** see "Retained scene"
  below.

## Arithmetic (`animate/src/transform/`)

- `matrix3d.rs`: `Matrix3d`, CSS `matrix3d()`, column-major, y down, z
  towards the viewer. The matrix stores `f64` (`new_f64`, `to_array_f64`;
  `new`, `to_array` and `get` keep their `f32` signatures). Products,
  inverses and `flatten` stay in `f64` until the final read, so planes that
  are coplanar by construction stay coplanar to `f64` rounding. Constructors
  follow §16 (`rotate3d` from `sin(α/2)cos(α/2)` and `sin²(α/2)`; an axis
  that cannot be normalised is no rotation; `perspective` clamps below 1 px
  and `None` is the identity). `is_2d` is CSS's exact "2D matrix";
  `to_affine` is `Some` only then. `flatten` is the plane as drawn (a
  `Homography`); `flattened` zeroes the depth output (`transform-style:
  flat`). `is_finite` also requires every value to fit in `f32`.
- **Singularity is exact:** `Matrix3d::inverse`, `Matrix3d::is_singular`
  (and the 2D and homography counterparts) fail only when no inverse fits in
  `f32`: a determinant of exactly zero, a non-finite value, or an inverse
  past `f32`. However small, a map that can be undone is invertible, still
  hit-tests and blends smoothly.
- **Backface (`Matrix3d::is_front_facing`):** §10's `m33` test is not enough
  for off-axis perspective and mirrors. A box's front faces the viewer when
  `(M⁻¹)₃₃ > 0`, i.e. `cof₃₃(M)·det(M) > 0`, with the eye at infinity along
  `+z` after the perspective division: §10 for a rotation, a 2D mirror stays
  visible, off-axis perspective is judged as drawn. `det = 0` falls back to
  `m33 ≥ 0`.
- `homography.rs`: `Homography`, 3×3 by rows over `(x, y, w)`. `map_point`
  has no image for `w ≤ 0` (§4.2). `inverse` is the true inverse, so the sign
  of its `w` says whether a point's preimage is in front of the eye.
  `clip_quad` cuts at `w = NEAR_W · max w⁺` (`1e-6` of the largest positive
  corner `w`) by homogeneous Sutherland–Hodgman before the division. The cut
  is public as `transform::clip_near_edges`, which also reports which input
  edge each output edge came from; it is shared by the ordering, the clips,
  the bounds (`map_bounds`, `None` where there is none) and the hit test.
  `to_local`, `Layer`'s pointer mapping and both samplers apply it on the
  screen side (`0 < w' ≤ 1/near_cut`), so drawn pixels and hit testing
  agree. `jacobian_at` supplies the per-pixel projective Jacobian for
  1-device-pixel edge and corner ramps; `affine_approximation` bounds the
  error of the 1/64-device-pixel affine fast path; `normalised` scales the
  `w` row to at most 1 so shader gradients stay within `f32`.
- `decompose3d.rs`: `Decomposed3d` and `Quaternion`, §13.1 in `f64`. Three
  spec corrections, each tested: §13.1.3's `rotationMatrix` is read row by
  column (avoiding a transpose), each skew step starts from the identity
  (avoiding a stale YZ shear), and quaternion extraction uses Shepperd's
  method (stable at exact half turns).
- **Slerp, a departure from §13.1.2:** rotation blending uses
  `Quaternion::slerp`, which takes the shorter arc (it negates one end when
  their dot product is negative), in the numerically stable form
  `atan2(|v|, a·b)`. The literal §13.1.2 formula, which does not negate, is
  `Quaternion::slerp_raw`. The two differ only for decomposed rotations more
  than half a turn apart (more than 90° in quaternion terms); pairs of named
  rotations interpolate as functions and are not affected.
- `function.rs` and `list.rs`: CSS Transforms 2 §14 pairing;
  `TransformOrigin` carries depth `z` (5 components).
  `TransformList::interpolate_at(to, t, reference)` keeps matched functions
  as functions (percentages and whole turns kept) and blends matrix pairs or
  mismatched remainders by 2D or 3D decomposition against `reference`.
  `TransformList` and `TransformOrigin` implement the pure `Interpolate`
  (percentages resolve against `InterpolateContext::reference`, or a box of
  no size without one).
- `pose.rs`: `TransformList` implements `Target`, so `Motion::to` /
  `Motion::to_with` (with `Option<Size>`) keeps a one-component progress
  track and the two ends in an `ArcSwap`, yielding `Anim<TransformPose>`.
  An interrupted transition whose start needs a box keeps a snapshot
  resolved on the first `resolve(box)`, while the new target keeps resolving
  against the current box.
- `scene.rs`: `order` builds an `f64` BSP in post-projective space (after
  near-plane clipping, where projective maps preserve planarity and the eye
  sits at `+z` infinity). Splitters use each polygon's plane about its centre
  with a normal-only rounding margin. Planes enter in painting order, so
  coplanar ties keep paint order. Visibility (`Plane::draws`) is judged once
  per source plane before the BSP (front facing, in front of the near cut,
  finite `f32` corners, at least `THINNEST` = 1/64 device pixel thick).
  - **Budget:** `order_within(planes, scale, &mut Budget)` and
    `order_deep(..) -> Vec<DeepFragment>` (corners in `f64`, with depth)
    share one `Budget` per frame of a context (`MAX_FRAGMENTS` = 4096
    pieces). When it runs out the rest is depth-sorted by centroid: nothing
    is dropped, a warning is logged once, and `Budget::is_exceeded` tells
    the host to hit-test with `front_most_in`. A batch in which no piece has
    a plane is drawn in painting order.
  - `Piece` / `order_pieces` / `Splitter` expose the BSP for callers that
    bring their own pieces.
  - `front_most` / `front_most_in` hit-test against the same geometry.

## Flat 3D composites (`texture_cache/src/`)

- `cached.rs`: `placement` computes the 4×4 effective transform (2D lists
  stay `Affine`; 3D lists use `Matrix3d` around `(origin.x, origin.y,
  origin.z)`). The flat map reduces to an `Affine` when
  `geometry::nearly_affine` proves a deviation of at most 1/64 device pixel
  over the drawn extent; otherwise it takes the projective path (never live,
  never snapped, clipped to the near-clipped polygon, morphs composed into
  the 4×4).
- `composite.rs` + `shader/composite.wgsl` + `shader/warp.wgsl`:
  `Projection` and the mask carry a homogeneous `w` row, divide per
  fragment, discard behind the near cut and evaluate edge ramps and
  rounded-corner Jacobians by the quotient rule under perspective.
- `resample.rs` (tiny-skia): the same inverse, near cut, Jacobian ramps and
  reconstruction kernels on the CPU.

## Retained scene (`texture_cache/src/`)

- **`Layer` and `Node` (`cached.rs`, `node/`):** `layer(content)` keeps its
  texture in widget tree state; `.cache(TextureCache)` attaches an explicit
  handle. Each layer owns an `Rc<Node>` holding its picture (texture
  geometry, composite map, member map, perspective, flags, backface), its
  members in paint order, each member's attachment (translation and clips
  between parent and member), its version and its strategy. A layer whose
  widget state leaves the tree is kept until its window's next frame
  boundary.
- **Direct compositing and group surfaces:** members are composited directly
  under their composed parent chain whenever semantics allow. A group
  surface (own plane plus members) is built only at grouping boundaries:
  opacity < 1, rounded corners, warps or morphs with members, filters, or
  glass reading the layer's flattened picture.
- **Clips (`clip.rs`):** a clip is a convex polygon of any number of
  vertices, carried through each ancestor's map with the shared near cut and
  intersected in `f64`. Both backends cover a pixel by `Π clamp(0.5 + d, 0,
  1)` over device half-planes. On wgpu a frame's half-planes live in one
  read-only storage buffer that grows; a composite whose clip would not fit
  in the device's storage limit (millions of planes) is not drawn, and the
  error is logged. Unchanged clips keep their allocation
  (`ClipPolygon::reuse`).
- **Strategies (`Texture`, `Live`, `Tiled`):**
  - `Texture`: one texture for the layer's own plane.
  - `Live` (`live_at_rest`): retains a display list and replays it directly
    when the composed map and clip are expressible by iced (content with
    `text_editor` or canvas geometry records instead).
  - `Tiled`: content larger than the renderer fits (or minified past level
    4) is recorded in tiles with a 4-texel gutter through the widget's own
    `draw`, at most 64 tiles, over a window of 2²⁴ texels around the visible
    region. Coarse levels are box-filtered 2×2 in linear light
    (`reduce.rs`; on wgpu `reduce_gpu.rs` + `shader/reduce.wgsl`, a hardware
    box filter that runs on GL too) within a 64 MiB pyramid budget.
    `TextureCache::invalidate_region` redraws only overlapping areas;
    `invalidate()` uses an order-free area hash (`hash.rs`, `hash_gpu.rs`,
    `shader/hash.wgsl`) so unchanged areas skip reduction. An adapter
    without compute shaders skips the hash: every area counts as changed.
- **Stacking layers and overflow (`stack.rs`):** every layer a widget opens
  clips its members unless opened as a stacking layer.
  `iced_texture_cache::Stack` (`stack!`) opens stacking layers by default
  (CSS `overflow: visible` for nested members) and real clips with
  `.clip(true)`; stock `iced::widget::Stack` still works and clips
  overflowing members at its viewport.
- **Culled discovery (`discovery.rs`):** opt-in per layer with
  `Layer::culled_discovery(true)`. A standard `Widget::operate` walk (no
  drawing, no shaping) observes `Operation::scrollable` scopes, layout
  bounds, luminate clipping containers and nested candidate layers, and works
  with stock and third-party containers. It widens the view to include
  candidates whose transformed footprint, ink overflow (a blur or shadow
  reaching into view) included, intersects it, or that a visible reader
  demands; it refreshes when layout, scroll, structure, transforms or
  coverage change, and falls back to a full traversal if a culled pass sees
  an unexpected member order or translation.
- **`Pager`:** wraps each page in a `Layer` (live at rest). By default the
  slide is in the layout. `Pager::fixed_layout(true)` lays the pages out in a
  fixed row and applies the slide in the composite, carried on the page's
  node, so sliding re-composites without traversing the subtree and the
  resting frame is computed by the same expression as the sliding one. A
  fixed-layout pager snaps its pages `LayoutOnly` whatever `pixel_snap`
  says.
- **Resource reclamation:** unused evictable textures are freed at the frame
  boundary after one idle frame.

## 3D rendering contexts (`texture_cache/src/context.rs`, `context_gpu.rs`)

- `Layer::perspective(d)` about `perspective_origin` applies
  `T(o)·perspective(d)·T(−o)` to the members' placements.
- `transform_style(TransformStyle::Preserve3d)` with no grouping property
  (opacity < 1, corners, a live warp, a morph, a non-`none` `filter` or
  `backdrop_filter`) extends or establishes a 3D rendering context.
- **Flattening:** a `transform-style: flat` layer flattens its members'
  depth into its own plane (`map · Z`, keeping row `z` for an outer
  perspective) before carrying them; a context root inside a flat parent
  orders in its own space before flattening into the parent's plane.
- **Clips are grouping:** a clip between a `preserve-3d` layer and its member
  (a `scrollable`, for example) flattens the member into the layer's plane,
  as CSS's grouping properties do. iced's `container(..).clip(true)` opens
  no clip (it only narrows the viewport), so it does not flatten.
- **Backface of flattened members:** a member flattened into a flat layer
  has its back judged in that layer's plane, and the members of a flat layer
  culled as a hidden back are culled with it.
- **Drawing (`draw_context`):**
  1. Collect the participating `ContextPlane`s from the retained node tree.
  2. Split and order them back to front in `f64` (`scene::order_deep`, one
     budget per frame), clipping footprints by ancestor clips and morph
     crops. `context_extent` measures warped planes by the area they draw.
  3. Weld shared edges: where two fragments meet along a whole edge (cube
     faces, the halves of a fold), the edge is drawn as a cut within one
     plane is, each pixel to one side only (top-left rule), so no background
     shows through. A T-junction keeps its ramp.
  4. On wgpu (`context_gpu.rs` + `shader/context.wgsl`): each convex
     fragment is a tight quad (corners clamped to the viewport) with up to 8
     edge half-planes; `Original` and `Near` edges get analytic 1-pixel
     anti-aliasing, `Split` edges crisp top-left ownership. One bind group
     per plane with dynamic-offset uniforms.
  5. On tiny-skia (`context.rs`): the same fragments, edge rules and
     reconstruction kernels into a software pixmap.
- **Hit testing:** tests the last-drawn planes' clipped footprints and hit
  boxes at the pointer in `f64` depth and paint order, and delivers the local
  point to the front-most hit participant. Past the budget, depth ties are
  broken by the drawn order of the piece containing the point. Filter
  overflow lies outside the hit box.

## Animation storage (`animate/src/value.rs`, `slots.rs`, `engine.rs`)

`Animatable` reads and writes slices of any `COMPONENTS` length on one track
(shared timeline, phase, delay, repeat cycle; an independent spring and
velocity per component). Components live inline up to `INLINE_COMPONENTS`
(4) with no heap allocation and spill to the heap beyond (such as the
5-component `TransformOrigin` or the 8-component `Corners`). Key reuse with
a mismatched shape or kind is a `debug_assert!` and a `log::error!`, and in
release builds degrades to a fresh track.

## Tests

- Unit tests in `animate/src/transform/` (§16 matrices, perspective,
  backface, near-plane clipping, Jacobians, 3D decomposition round trips,
  slerp, §14 pairing, deferred-snapshot transitions, ordering and hit-test
  invariants, the shared budget) and in `texture_cache/src/context.rs`
  (fragment welding, hit order past the budget, depthless polygons).
- `iced_texture_cache`'s 3D suites on tiny-skia and wgpu (ignored without an
  adapter): perspective, perspective-correct sampling, near-eye clipping,
  hit testing through perspective, crossing cards, flattening, backface,
  context visibility and rounding, seams, LOD, extreme placements.
- The retained-scene suites: layers, clips, tiles, seams, LOD, extremes, far
  content, propagation, footprint, members, culling, and the
  retained-against-fresh differential checks on both backends.
