# 3D transforms

CSS Transforms 2 on top of the 2D design in `affine-transforms.md`, which
still holds for every 2D placement: a matrix that is exactly a 2D one is kept
as an `Affine`, and 2D lists keep 2D arithmetic bit for bit.

## Current architecture

- **Backend-free 3D arithmetic (`animate/src/transform/`):**
  - `matrix3d.rs`, `homography.rs`, `decompose3d.rs`, `function.rs`, `list.rs`,
    `pose.rs`: 4×4 CSS `matrix3d()` arithmetic, homogeneous near-plane
    clipping, 3D matrix decomposition with quaternion slerp, and
    box-dependent `TransformPose` transitions driven by `Motion::to` /
    `Motion::to_with`.
  - `scene.rs`: back-to-front `f64` BSP splitting (`scene::order`) in
    post-projective space, tagging every convex fragment edge as `Original`,
    `Near`, or `Split`, and sharing exact `f64` geometry with `O(N)` hit
    testing (`scene::front_most`).
- **3D context renderer (`texture_cache/src/context.rs`,
  `texture_cache/src/context_gpu.rs`, `shader/context.wgsl`,
  `shader/warp.wgsl`):**
  - `src/context.rs`: `ContextPlane`, plane collection, BSP ordering via
    `iced_animate::transform::scene::order`, rounded corners, clips, opacity,
    `O(N)` `f64` hit testing, and CPU (`tiny-skia`) rasterisation.
  - `src/context_gpu.rs` + `shader/context.wgsl` (+ `shader/warp.wgsl`): a
    single static WGSL shader module compiled once per target format, with
    zero storage buffers, zero fragment read-write buffers (WebGL2/GLES
    safe), zero destination copies, and zero blocking GPU→CPU readbacks.
  - Ordinary 3D contexts (`ContextPrimitive`) draw back-to-front `f64` BSP
    fragments directly inside `iced_wgpu`'s active render pass using hardware
    `wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING`. Original and near-plane
    edges receive analytic 1-pixel edge anti-aliasing, while shared BSP split
    edges use crisp top-left ownership so crossing planes meet cleanly without
    seams or double-blending.
  - Retained offscreen and glass-group renders (`render_retained_planes`) use
    the same static shader module in a single GPU command submission, handling
    `Over`, `Replace`, all `GroupMode` formulas, and authored scope underlays.
- **Retained scene & universal culled discovery (`texture_cache/src/cached.rs`,
  `node.rs`, `clip.rs`, `discovery.rs`, `stack.rs`):**
  - `Layer` caches its own plane and retains member `Layer`s in `Rc<Node>`
    trees, compositing directly wherever semantics permit and building group
    surfaces or tiled LOD pyramids when required.
  - `discovery.rs` implements universal opt-in culled discovery
    (`Layer::culled_discovery(true)`) using standard `Widget::operate`
    directly on stock `iced::widget::*` and third-party containers (no forked
    reporting widgets or custom reporting trait).

## Arithmetic (`animate/src/transform/`)

- `matrix3d.rs`: `Matrix3d`, CSS `matrix3d()`, column-major, y down, z
  towards the viewer. Constructors follow §16 exactly (`rotate3d` from
  `sin(α/2)cos(α/2)` and `sin²(α/2)`; an axis that cannot be normalised is no
  rotation; `perspective` clamps below 1 px and `None` is the identity).
  Products, determinants and inverses run in `f64`; `inverse` narrows with
  `Affine::inverse`'s check. `is_2d` is CSS's exact "2D matrix"; `to_affine`
  is `Some` only then. `flatten` is the plane as drawn (a `Homography`);
  `flattened` zeroes the depth output (CSS `transform-style: flat`).
- **Backface:** §10's `m33` test is insufficient for off-axis perspective and
  mirrors. A box's front faces the viewer when `(M⁻¹)₃₃ > 0`, i.e.
  `cof₃₃(M)·det(M) > 0`, with the eye at infinity along `+z` after the
  perspective division: §10 for a rotation, a 2D mirror stays visible,
  off-axis perspective is judged as drawn. `det = 0` falls back to `m33`.
- `homography.rs`: `Homography`, 3×3 by rows over `(x, y, w)`. `map_point`
  has no image for `w ≤ 0` (§4.2). `inverse` is the true inverse, not one up
  to scale, so the sign of its `w` says whether a point's preimage is in
  front of the eye. `clip_quad` cuts at `w = NEAR_W · max w⁺` (`1e-6` of the
  largest positive corner `w`) via homogeneous Sutherland–Hodgman before
  division (`clip_near`, shared by `clip_quad`, `bounds_of` and `scene`).
  That cut is the single near-plane condition (`near_cut`, `is_in_front`):
  `to_local`, `Layer`'s pointer mapping and both samplers apply it on the
  screen side (`0 < w' ≤ 1/near_cut`), so drawn pixels and hit testing agree.
  `jacobian_at` supplies the per-pixel projective Jacobian for 1-device-pixel
  edge and corner ramps; `affine_approximation` computes an exact error bound
  for the 1/64 device-pixel affine fast path; `normalised` scales the `w` row
  to at most 1 so shader gradients stay within `f32`.
- `decompose3d.rs`: `Decomposed3d` and `Quaternion`, §13.1 in `f64`. Three
  spec corrections verified by tests: §13.1.3's `rotationMatrix` is read row
  by column (avoiding a transpose), each skew step starts from the identity
  (avoiding a stale YZ shear), and quaternion extraction uses Shepperd's
  method (stable at exact half turns, normalised to `w ≥ 0`, first non-zero
  component positive at `w = 0`). Slerp follows §13.1.2 (no shortest-arc
  flip, using the numerically stable orthogonal projection `atan2(|v|, a·b)`);
  `Quaternion::slerp_shortest` offers shortest-arc interpolation explicitly.
- `function.rs` & `list.rs`: CSS Transforms 2 §14 pairing; `TransformOrigin`
  carries depth `z` (5 components). `TransformList::interpolate_at(to, t,
  reference)` keeps matched functions as functions (preserving percentages
  and whole turns) and blends matrix pairs or mismatched remainders by 2D or
  3D decomposition against `reference`.
- `pose.rs`: `TransformList` implements `Target`, so `Motion::to` /
  `Motion::to_with` (with `Option<Size>`) keeps a one-component progress track
  and `TransformEnds { from: Start, to, run, rest }` in an `ArcSwap`, yielding
  `Anim<TransformPose>`. Interrupted transitions whose start needs a box keep
  a shared `Pending` `OnceLock` snapshot resolved on the first `resolve(box)`
  call, while the new authored target continues resolving against the current
  box.
- `scene.rs`: `order` builds an `f64` BSP in post-projective space (after
  near-plane clipping, where projective maps preserve planarity and place the
  eye at `+z` infinity). Splitters use each polygon's plane about its centre
  with a normal-only rounding margin so screen translation never alters depth
  tolerance. Planes enter in painting order so coplanar ties preserve paint
  order. Visibility (`Plane::draws`) is judged once per source plane before
  the BSP (visible face, in front of near cut, finite `f32` corners, thickness
  ≥ `THINNEST` = 1/64 device pixel), so edge-on or invisible planes never
  fragment visible planes. `order` returns convex fragments back to front with
  every edge tagged `Original`, `Near`, or `Split` (shared split vertices
  match exactly). `front_most` runs `O(N)` containment and `f64` plane
  inversion against the same geometry.

## Flat 3D composites (`texture_cache/src/`)

- `cached.rs`: `placement` computes the 4×4 effective transform (2D lists stay
  in `Affine`; 3D lists use `Matrix3d` around `(origin.x, origin.y, origin.z)`).
  `flat_map` reduces to an `Affine` whenever `geometry::nearly_affine` proves
  deviation ≤ 1/64 device pixel over the drawn extent; otherwise it takes the
  projective path (never live, never snapped, clipped to the near-clipped
  polygon, with morphs composed into the 4×4).
- `composite.rs` + `shader/composite.wgsl` + `shader/warp.wgsl`: `Projection`
  and `Mask::to_shape` carry a homogeneous `w` row, divide per fragment,
  discard behind the near-plane cut (`within_cut`), and evaluate edge ramps
  and rounded-corner Jacobians via the quotient rule under perspective.
  Hardware `PREMULTIPLIED_ALPHA_BLENDING` and hardware bilinear sampling
  (`textureSampleLevel`) apply identically to 2D and flat 3D composites.
- `resample.rs` (tiny-skia): evaluates the matching projective inverse,
  near-plane cut, per-pixel Jacobian ramps, and reconstruction kernels on the
  CPU.

## Retained scene (`texture_cache/src/`)

- **`Layer` and `Node` (`cached.rs`, `node.rs`):** `layer(content)` keeps its
  texture in widget tree state; `.cache(TextureCache)` attaches an explicit
  handle. Each layer owns an `Rc<Node>` holding its `Picture` (texture
  geometry, snapped/morphed/3D composite map, member map, perspective,
  preserve/grouped flags, backface), its members in paint order, each
  member's `Attachment` (translation and clips between parent and member),
  version, and `Strategy`.
- **Direct compositing vs group surfaces:** members are composited directly to
  the target under their composed parent chain whenever semantics allow. A
  group surface (own plane plus members) is built only at genuine grouping
  boundaries: opacity < 1, rounded corners, warps/morphs with members,
  filters, or glass reading the layer's flattened picture.
- **Clips (`clip.rs`):** `ClipPolygon` represents an arbitrary-vertex convex
  polygon (no fixed vertex limit), formed by carrying each ancestor clip
  through its map with `Homography::clip_quad` and intersecting in `f64`
  (Sutherland–Hodgman). Both backends evaluate `Π clamp(0.5 + d, 0, 1)` over
  device half-planes. On wgpu, half-planes live in a growable storage buffer
  (or `Rgba32Float` texture fallback for WebGL2/GLES) split into pages as
  needed, falling back to a tiled `R32Float` coverage mask if a single clip
  exceeds one page. Layers reuse unchanged `ClipPolygon` allocations via
  `ClipPolygon::reuse`.
- **Strategies (`Texture`, `Live`, `Tiled`):**
  - `Texture`: single texture for the layer's own plane.
  - `Live` (`live_at_rest`): retains a `DisplayList` (`display_list.rs`) and
    replays it directly when the composed map and clip are expressible by
    iced (content containing `text_editor` or `canvas` geometry records a
    texture or tiles instead).
  - `Tiled`: content larger than `TextureRenderer::fits` (or minified past
    level 4) is recorded in 1024-texel tiles with a 4-texel gutter through the
    widget's own `draw`, using a quadtree of up to 64 tiles and 15 LOD levels
    (levels 0..=14 over a 2²⁴-texel window around the visible region). Coarse
    levels 1–4 are prefiltered via 2×2 linear-light area reductions
    (`reduce.rs`, `reduce_gpu.rs`, `shader/reduce.wgsl`, 64 MiB pyramid
    budget); levels > 4 assemble from areas drawn at `L − 2` (bounded work).
    `TextureCache::invalidate_region` redraws only overlapping areas;
    `invalidate()` uses a 128-bit order-free area hash (`hash.rs`,
    `hash_gpu.rs`, `shader/hash.wgsl`) so unchanged areas skip reduction
    without stalling the frame.
- **Stacking layers & overflow (`stack.rs`):** every `start_layer` opened by
  a widget clips members unless opened via
  `TextureRenderer::with_stacking_layer`. `iced_texture_cache::Stack`
  (`stack!`) opens stacking layers by default (allowing CSS `overflow: visible`
  for nested members) and real clips when `.clip(true)` is set; stock
  `iced::widget::Stack` remains usable and clips overflowing members at its
  viewport. The renderer omits empty layers before handing them to `iced_wgpu`
  so `iced_graphics::layer::Stack::merge` cannot inherit an empty layer's
  bounds.
- **Universal culled discovery (`discovery.rs`):** opt-in per layer via
  `Layer::culled_discovery(true)`. Runs a standard `Widget::operate` walk (no
  drawing, no text shaping, no canvas generation) observing stock
  `Operation::scrollable` scopes, layout bounds, luminate clipping containers,
  and nested candidate `Layer`s. Works directly with stock `iced::widget::*`
  and third-party containers without any widget forks or reporting trait.
  Widens the visible viewport to include selected candidates whose transformed
  footprints intersect view (or are demanded by a visible reader), refreshes
  whenever layout/scroll/structure/transforms or visible coverage change, and
  falls back automatically to a full traversal if a culled pass observes an
  unexpected member order or translation.
- **`Pager` and `ContentStack`:** wrap each page in a `Layer` (live at rest);
  `ContentStack` retains its slide offset on the page's `Node::carried` so
  sliding re-composites without traversing the subtree.
- **Resource reclamation:** unused evictable textures (surfaces, surface
  tiles, unused strategy textures) are freed at the frame boundary after one
  idle frame (`Entries::trim`, `Node::release_unused`).

## 3D rendering contexts (`texture_cache/src/context.rs`, `context_gpu.rs`)

- `Layer::perspective(d)` about `perspective_origin` applies
  `T(o)·perspective(d)·T(−o)` to members' placements.
- `transform_style(TransformStyle::Preserve3d)` with no grouping property
  (opacity < 1, corners, live warp, morph, any non-`none` `filter` or
  `backdrop_filter`) extends or establishes a 3D rendering context.
- **Flattening (D29):** a `transform-style: flat` layer flattens its members'
  depth into its own plane (`map · Z`, keeping row `z` for outer perspective)
  before carrying them; a context root inside a flat parent orders in its own
  space (`node::own_depth`) before flattening into the parent plane.
- **Drawing (`draw_context`):**
  1. Collect participating `ContextPlane`s from the retained `Node` tree (no
     widget traversal).
  2. Split and order planes back to front in `f64` post-projective space via
     `iced_animate::transform::scene::order`, clipping footprints by ancestor
     clips and morph crops.
  3. On wgpu (`context_gpu.rs` + `shader/context.wgsl`): emit each convex
     fragment as a tight quad with up to 8 edge half-planes (`edges`), where
     `Original`/`Near` edges apply analytic 1-pixel anti-aliasing and shared
     `Split` edges apply crisp top-left ownership (`+1.0` inclusive / `-1.0`
     exclusive), preventing seams and double-blending where planes intersect.
     Ordinary contexts render directly inside `iced_wgpu`'s render pass with
     hardware `PREMULTIPLIED_ALPHA_BLENDING` (zero destination copies, zero
     readbacks). Retained offscreen/glass-group renders execute in one GPU
     command submission with `Over`, `Replace`, `GroupMode`, and underlay
     paths.
  4. On tiny-skia (`context.rs`): rasterise the same BSP fragments with the
     same edge-AA and top-left split ownership rules and reconstruction
     kernels into a software pixmap.
- **Hit testing (`node::context_hit`):** tests the last-drawn planes' clipped
  footprints and hit boxes at the pointer in `f64` depth + paint order,
  delivering the local point to the front-most hit participant and
  `Unavailable` to all others. Filter overflow lies outside the hit box.

## Animation storage (`animate/src/value.rs`, `slots.rs`, `engine.rs`)

`Animatable` reads and writes slices of any `COMPONENTS` length on one track
(shared timeline, phase, delay, repeat cycle, with an independent spring and
velocity per component). Components live in `Slots` / `AtomicSlots`: inline up
to `INLINE_COMPONENTS` (4) with zero heap allocation, spilling to the heap
beyond (such as 5-component 3D `TransformOrigin`). Key reuse with a mismatched
shape or kind triggers a `debug_assert!` and `log::error!` and degrades safely
to a fresh track in release builds.

## Tests

- Unit tests in `animate/src/transform/` (§16 matrices, perspective, backface,
  near-plane clipping, per-pixel Jacobians, 3D decomposition round trips,
  slerp, §14 pairing, deferred-snapshot transitions, `scene::order` vs
  `front_most` invariants).
- `texture_cache/tests/transform3d.rs` (tiny-skia and wgpu): perspective
  foreshortening, perspective-correct sampling, near-eye clipping, hit testing
  through perspective, intersecting 3D cards, flat-parent flattening, and
  extreme placements.
- `texture_cache/tests/layers.rs`, `clips.rs`, `tiles.rs`, `seams.rs`,
  `lod.rs`, `extremes.rs`, `far_content.rs`, `propagation.rs`, `footprint.rs`,
  `members.rs`, `culling.rs`, `differential.rs`, and `review.rs`: retained
  scene, arbitrary polygon clips, tiling/LOD/seams/invalidation, universal
  culled discovery, and retained-vs-fresh differential verification across
  both backends.
