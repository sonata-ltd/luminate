# 3D transforms

CSS Transforms 2 on top of the 2D design in `affine-transforms.md`, which
still holds for every 2D placement: a matrix that is exactly a 2D one is kept
as an `Affine`, and 2D lists keep 2D arithmetic bit for bit.

Status: the backend-free arithmetic, transitions and context geometry (M1),
single flat 3D composites on both backends (M2), `Layer` with members
composited separately (M3) and preserve-3d contexts drawn with 4× sample
coverage on both backends (M4) are implemented.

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

## The retained scene (M3, revised; `texture_cache/src/`)

- `Layer` (`cached.rs`; `Cached` is an alias, `layer(content)` keeps its
  texture in the tree state, `cache(TextureCache)` names one) records its
  **own plane**: its content without the layers inside. Those are its
  members, composited after it — CSS's paint order for a transformed box.
- **Nodes** (`node.rs`). Each layer keeps an `Rc<Node>` in its tree state:
  its `Picture` (texture geometry, the composite with its map — snapped,
  morph folded in, 3D depth kept — the map its members are carried by,
  perspective, preserve/grouped flags, backface), its members in paint
  order, each member's `Attachment` (the content translation and the clip
  layers between, collapsed to one rectangle in the parent's layout
  space), a version bumped on every change, and its rendering strategy.
  A layer writes its picture in `update(RedrawRequested)` and in `draw`;
  members and attachments are written only when the parent's own content
  is drawn (`layer_context::Parent::join`, under `Frame::Exclude`).
- **No per-frame traversal.** The root draws the scene from the nodes
  (`node::render`). A member's texture is recorded when its layer's own
  `draw` runs: inside its parent's record, or — when the parent's texture
  is reused — through a *reach* (`Layer::reach`): the parent's content
  drawn with primitives dropped, triggered only by a member marking its
  ancestors `pending` because its own texture is stale.
- **Clips** (`clip.rs`). `ClipPolygon`, convex, any number of vertices:
  no fixed clip-complexity limit, and rendering consistent across the
  supported backends within available resources and numerical precision.
  A member's clip is each ancestor's attachment rectangle carried through
  that level's map with the shared near-plane cut (`Homography::clip_quad`,
  so a perspective-clipped rectangle may be a pentagon), intersected
  (Sutherland–Hodgman in `f64`). Both backends cover a pixel by
  `Π clamp(0.5 + d, 0, 1)` over the polygon's device half-planes, in the
  polygon's order (`Composite::clip`, `Resample::clip`; on wgpu
  `Params::clip` names a run in the frame's clip storage); an edge on a
  pixel boundary clips as a scissor. `None` is no clip; an empty
  intersection is an empty clip and draws nothing. Culling is per plane:
  `draw_cached` culls each composite by its own map, clip and viewport.
  - *Shared, interned.* The points are immutable shared data
    (`Arc<[Point]>`), so `Composite` is `Clone`, not `Copy`: cloning a
    composite or retaining a display list shares them. `ClipPolygon::new`
    interns by the points' bits (a thread-local table): an unchanged clip
    reuses its allocation frame after frame (`testing::clip_allocations`).
    The table sweeps only when it has doubled since its last sweep,
    dropping entries nobody holds and nobody asked for over two sweeps'
    time, so a scene at rest never sweeps.
  - *GPU storage.* Each frame's half-planes are appended to one growable
    store, bound as group 1 of the composite pipeline: a read-only storage
    buffer, or — where the fragment stage has no storage buffers (WebGL2)
    — an `Rgba32Float` texture of 1 024 planes a row read by `textureLoad`.
    Both hold the same `f32`s and the shader multiplies them in the same
    order, so the two draw the same bytes (`tests/clips.rs` forces the
    texture on a native adapter through `testing::force_clip_texture` and
    compares, anti-aliased edges and group opacity included). A store
    holds at most what the device allows (`max_storage_buffer_binding_size`
    and `max_buffer_size`, or `max_texture_dimension_2d` rows); a frame
    with more planes fills further stores, *pages*, kept across frames,
    and each composite binds the page holding its run, so the split costs
    a bind group switch, not a pass. A single clip with more planes than a
    whole page is drawn from a **coverage mask**: the clip's coverage of
    each pixel centre, by the same rule (`clamp(0.5 + d)` per plane, the
    product in order, in `f32`), computed on the CPU over the part of the
    target the composite can draw (its bounds, in device pixels, within the
    target) and kept as `R32Float` (no rounding added), in tiles no larger
    than the device's texture limit that partition that region; each tile is
    an instance of the composite drawn in its own slot (the order of
    composites is kept), outside its tile it covers nothing. Tiles are
    kept across frames by the planes' bits and their rectangle (transforms
    and scale are in the device planes), so a still clip is rasterised
    once. Measured: byte-identical to the planes on every deep-clip case,
    in one tile and in tiles of 16 texels, with overlapping and moving
    clips and group opacity (`testing::simulate_clip_mask_tile`). The CPU
    backend evaluates coverage directly and has no store to exceed. Tested under
    a simulated limit (`testing::simulate_clip_plane_limit`: 64 planes in a
    buffer, one row in a texture, against the unlimited frames byte for
    byte). The deep-clip test compares each frame with the geometry
    within one level; a nest in a group at opacity α within 1 + α + 0.01:
    two eight-bit writes (the group's surface, then its blend), and Vulkan
    lets a float-to-unorm write return either neighbouring integer, only
    recommending round-to-nearest. Intel's and llvmpipe's blends do not
    round to nearest — iced's own quads at alpha ½ over white come out a
    level low for 127 of 256 grey levels on Intel and 64 on llvmpipe, none
    on NVIDIA — so the group case measures 1.21 there (NVIDIA under 0.9).
    Several passes were not used. A custom primitive gets passes of its own only
    through `Primitive::render`, which `iced_wgpu` calls when `draw`
    returns `false` (`iced_wgpu` 0.14 `src/primitive.rs` 47 and 60, `draw` and
    `render`); and it calls them late: in a layer it first draws every
    primitive whose `draw` succeeds in the shared pass, collecting the
    others (`src/lib.rs` 544–575, `need_render.push`), ends the pass, then
    renders the collected ones (593–603) and begins a new pass (605). A
    composite needing passes would therefore land over every composite
    after it in its layer — after the merge above, every composite of a
    run. A pass per batch of planes would also have to carry coverage
    between passes in a target exact to the bit, with group opacity
    applied once in the last.
  - *Exactness, measured.* Nests of five squares 18° apart and ten 9°
    apart (20 and 40 edges), alone, in a group at half opacity (whose
    surface records the clipped members) and as 36 ten-deep nests in one
    frame (thousands of planes, growing the store), are within 1/255 of
    the coverage computed in the test from the squares' `f64`
    intersection on both backends, frame after frame. With the planes
    capped at 16 the same tests are off by 255.
- **Direct compositing** everywhere semantics permit: a member is drawn
  once, straight to the target, under its parent chain's map — rotation,
  skew and perspective included. A **surface** (own plane copied 1:1 plus
  members, re-composited from the nodes, never re-rasterised) is made only
  at genuine boundaries: group opacity < 1, a corner mask, a warp or morph
  of a layer with members, glass reading the layer's flattened picture.
- **Strategies** (`Strategy`): `Texture`; `Live` — a member at rest with
  `live_at_rest` keeps its content as a `DisplayList` (`display_list.rs`,
  `TextureRenderer::capture`/`replay`: every renderer call kept, records
  inside still recording) and is replayed at its place under an iced
  transformation, falling back to recording the list into its texture when
  the composed map or clip is not expressible (only content one texture
  holds is live as a member; content that cannot be kept — a text editor,
  canvas geometry — records a texture, or tiles); `Tiled` — content
  larger than the backend's texture limit (`TextureRenderer::fits`) is
  recorded in tiles **through the widget's own `draw`**, each under its
  translation and with its rectangle as the viewport, with no display
  list. Replaces item 1's upright in-place fallback, for members and roots
  alike; nothing is drawn upright or left out.
  - *Levels of detail.* Tiles form a quadtree over the layer's texel
    grid: a level-L tile is 1024 texels of `2^L` texels of the layer each
    (`TILE_TEXELS`, `node::visible_tiles`; levels 0 to 14,
    `MAX_TILE_LEVEL`: a grid has at most `2^24` texels a side, so one tile
    of the coarsest level covers it and the quadtree has one root). The
    quadtree is split from the
    coarsest tile while a leaf's texels are coarser than the device pixels
    it covers (the largest singular value of the map's Jacobian, measured
    at the corners and centre of its visible part, times the device scale)
    and the layer stays within 64 tiles (`MAX_TILES`, 256 MiB), the leaf
    furthest from its detail first. Only the cells the visible part meets
    are looked at, and each leaf's need and visible children are worked
    out once, so finding a frame's tiles looks at a bounded number of
    cells whatever the extent (a few hundred; `testing::tile_work`). So a far or heavily minified region —
    perspective, a morph — takes a coarser level, a genie (which may move
    any part anywhere: all of the layer is visible) shows all of the layer
    at whatever levels the budget holds, and nothing is ever left out.
  - *Prefiltering: coarse levels from finer content.* A level-L tile
    (L ≥ 1) is not drawn at its resolution: iced cannot sample an image
    over its footprint — `iced_wgpu` 0.14's image atlas has one mip level
    (`atlas.rs`: `mip_level_count: 1`) and a single-level Linear/Nearest
    sampler; `iced_tiny_skia` draws rasters with tiny-skia's `Bilinear` or
    `Nearest` pattern, no mipmaps — so an image drawn at half resolution
    is a point or two-tap sample (measured: a one-pixel black and white
    checkerboard comes out 128 or 127, an *encoded*-space average, where
    its area average in linear light is 188). Instead coarse tiles are
    assembled from a *reduction pyramid*: the content is drawn at full
    resolution in areas of 1024 texels on a grid from the layer's corner
    (`node::Area`), each area is halved level by level by 2×2 area averages
    (`reduce.rs`, `TextureRenderer::reduce`) and its reductions kept
    between frames, and a level-L tile is copied together from the level-L
    reductions of the areas under it, its gutter included (every coarse
    texel's footprint lies in one area). That holds up to level 4
    (`EXACT_LEVELS`); a coarser tile is assembled the same way from areas
    drawn at level `L − 2` (`SUPERSAMPLED_LEVELS`, `node::area_level`;
    areas are keyed by the level they are drawn at), each of its texels the
    linear-light average of 16 texels of the content drawn there. So a
    coarse tile costs at most 324 area draws (18 a side at level 4, the
    gutter reaching into the neighbours; 36 past it) whatever its level,
    where `4^L` at level 14 would be 268 million. So a far region shown again, or a
    coarse tile beside one built already, draws nothing
    (`a_far_region_shown_again_draws_nothing`); a level missing is reduced
    from the finest kept one.
  - *Incremental updates.* `TextureCache::invalidate_region(rect)` (layout
    space of the layer) marks only the areas and the full-resolution tiles
    it overlaps: they are drawn again, reduced again, and the coarse tiles
    over them assembled again from the cached reductions — about one
    full-resolution pass over the changed region
    (`invalidate_region_redraws_only_the_areas_it_overlaps`: one area
    drawn, one reduced). `invalidate()` still means everything may have
    changed: every area in use is drawn again and hashed
    (`TextureRenderer::hash_area`), and only areas whose hash changed get
    new reductions (`invalidate_reduces_only_the_areas_that_changed`). Both
    give the picture a from-scratch build gives, exactly.
  - *The area hash, and no stall.* `hash.rs`: four 32-bit lanes, each the
    wrapping sum over every texel of the murmur3 finaliser of the texel
    (its four bytes as a little-endian `u32`) xor its index times the
    lane's own odd multiplier xor the lane's own seed — 128 bits, distinct
    constants per lane. A sum is order-free, so the GPU computes it in
    parallel (`shader/hash.wgsl`, a compute pass: workgroup sums, then
    atomic adds into the area's slot) and gets the CPU's four numbers byte
    for byte (`hash_gpu::tests::the_gpu_hashes_byte_for_byte_as_the_cpu`,
    random content at four sizes; a one-constant change in one lane
    breaks exactly that lane). *How "changed" is resolved without a
    stall:* the GPU compares the new hash with the slot's kept one in a
    second dispatch and writes a changed flag into the slot; the area's
    reduction passes are issued again, each gated on that flag
    (`shader/reduce.wgsl` discards every fragment when it is clear), so an
    unchanged area keeps its old reductions with no CPU decision. The slot
    (48 bytes) is copied to a staging buffer and mapped asynchronously;
    its reading (hash, flag) reaches the CPU when a later non-blocking
    poll delivers it, for bookkeeping only (`testing::content_draws`
    counts areas found changed then). The consequence, accepted: on wgpu
    every coarse tile over a redrawn area is re-assembled that frame (cheap
    texture copies) and a group surface above re-records once, since the
    CPU does not know the answer yet; the software backend decides at once
    with the same function and skips both. No frame waits: the crate's one
    blocking read-back (`renderer::read_back_for_tests`) is counted
    (`testing::synchronous_readbacks`), and the invalidation tests assert
    the count does not move over `invalidate()` and its frame (with a
    blocking wait put into `hash_area` they fail: 18 against 9). *Strength:*
    not cryptographic. If the finaliser acts as a random function, when any
    texel changes each lane's sum moves by a uniform, independent amount,
    so a changed area keeps its hash with probability about 2⁻¹²⁸ per
    comparison: a stale picture once in some 3·10³⁸ redrawn areas — at a
    thousand areas a frame and 120 frames a second, once in about 10²⁸
    years. Content built to collide (the mix is public and invertible) can
    defeat it; content that happens to cannot in practice.
  - *Regions through every ancestor.* A region invalidated in a layer
    (`TextureCache::invalidate_region`) reaches every layer around it as a
    region (`ancestors::invalidate_regions_outwards`): grown by the
    footprint of a change (below), carried by the layer's own map into the
    layer around (its attachment and composite map as last drawn,
    `Node::place`) with that layer's perspective, as the bounds of the
    carried rectangle cut at the eye's plane (`ClipPolygon::mapped_rect`);
    then on by each layer's own map. Only where a map is missing (a warp),
    not finite or not invertible (|det| below 1e-6 of its entries' scale
    cubed: `rotateY(90°)` leaves 1e-8 in `f32`) is that ancestor, and every
    one further out, told "everything". A region wholly behind the eye is
    told to no one. A cache keeps at most 64 regions before it counts as
    invalidated whole. Tested on a chain of three ancestors — a member
    translated in a layer scaled in a layer turned in 3D in a tiled group
    seen through perspective — each told its region to 0.01 px of the
    geometry computed independently, every pixel that changes on screen
    inside what the group was told, one of the nine surface tiles the group
    uses recorded, the picture equal to a from-scratch build; and with the
    middle layer edge-on, the layers outside it told everything and the
    group recording the two tiles the outer member's whole footprint meets
    (`tests/propagation.rs`).
  - *The footprint of a change, in texel space.* Which output pixels can a
    change of layout region `R` of a layer reach? Sampling happens on
    texels, so the bound is derived there and only then carried into
    layout space.
    1. *Levels.* A layer shown at level `L` (its tiles, its group surface's
       tiles, or a prefiltered level of its texture: `Node::reach` takes
       the coarsest of all three it holds) samples texels of `2^L / s`
       layout units, `s` being its texels per unit at full resolution. A
       level-`L` texel is the 2×2 box average of four level-`L−1` texels
       on the grid from the layer's corner (`reduce.rs`); boxes do not
       overlap, so compounded over `L` halvings a full-resolution texel
       feeds exactly one level-`L` texel — the one over it. A change over
       `R` therefore changes level-`L` texels within one level-`L` texel
       of `R`: `R` grown by `2^L / s`.
    2. *Kernel.* The composite reconstructs with Catmull-Rom (4 taps,
       texels `base − 1 … base + 2` of the sample point) or bilinear (2
       taps); neither widens under minification (the kernel is not
       scaled: minified sampling aliases instead, which the levels are
       for). An output sample reads texels within two texels of it, so a
       changed texel reaches output samples within two texels: two more
       level-`L` texels, `2 · 2^L / s`.
    3. *Both levels.* Where tiles of different levels meet, each tile
       samples only its own level; taking the coarsest level the layer
       holds covers every footprint at once.
    4. *Mapping.* The grown rectangle `R + 3 · 2^L / s` is carried through
       the map of the composite that resamples it (bounds of the near-cut
       polygon, conservative under perspective); a layer that only
       carries its members into the next surface without resampling them
       (not a group) adds nothing; a group's surface, resampled when it is
       composited, adds its own `3 · 2^L / s` at the next step.
    5. *Glass* is not reached through regions: an input's stamp covers
       its whole footprint, cell plus slack plus the filter's gutter (since
       item 4, `FrostPlan::reach` of the shared kernel, plus a texel),
       which is the filter's whole reach.
    So `Node::reach` is `3 · 2^L / s` per resampling step. Tested
    (`tests/footprint.rs`, both backends): a member's patch in a tiled
    group under an outer layer drawn in place — the group at an eighth
    (levels 0 and 3 recorded, the member prefiltered), at fractional
    offsets with the patch across a surface-tile boundary, and tilted
    away under perspective (levels 0–2 meeting) — every changed screen
    pixel lies in what the outer layer was told, and the frame of the
    change and the next equal a full redraw. With the old fixed margin
    (two units per step), the minified case fails: 12 of 48 changed pixels
    outside; the other two pass either way.
  - *Each member accounted for on its own.* A group's surface tiles no
    longer hold its members' content versions in their stamps; instead,
    each time the group draws its surface tiles (`node::member_damage`),
    every member is accounted for independently before anything is
    combined: what it told (its regions, per member: `Node::tell`, keyed
    by the direct member the change came through); and where it changed
    without enough damage information — told "everything", or any record
    in its subtree no ancestor was told of (`Node::untold`, counted when a
    texture or list is recorded while its cache's generation is not the
    one last propagated), or its placement, picture or extent changed —
    its whole old and new footprints (`node::footprint`: each texture's
    extent grown by its reach and carried, its members' likewise; the
    whole surface under a warp or in a 3D context). A member that joins or
    leaves damages its footprint. The union is what records again. The
    mixed case — one member invalidated after it had propagated (nobody
    told) while another reports a 20 px region in the same frame — gives
    the frame of the change and the two after equal to a full redraw
    (`tests/members.rs`); with the untold count ignored it is left stale.
  - *Overflow is visible.* A member is clipped only by explicit clips
    (a clipping container, a scrollable), never by its parent's texture
    or viewport; CSS `overflow: visible`. iced's `Stack` opens a layer over
    the *viewport* for every child after the first, and a texture record
    and a reach draw with different viewports, so the member's attachment
    used to say which pass drew it last. A member overflowing its parent
    shows outside it on its first frames and after both are recorded
    again (`tests/members.rs`; with the viewport clip kept, the overflow
    is blank from the first frame).
  - *Pass-through layers, told by a sentinel viewport.* The renderer is
    told only a layer's bounds (`iced_core` 0.14 `renderer.rs:14`,
    `start_layer`). `Stack` opens its layers over the viewport it was
    handed, verbatim (`iced_widget` 0.14 `stack.rs:352`,
    `with_layer(*viewport)`; `float.rs:322` likewise, for its overlay); a
    scrollable over its bounds cut to the viewport (`scrollable.rs:1187`,
    `with_layer(visible_bounds)`, and only when its content overflows).
    Handed the layer's box, a scrollable exactly that size and a `Stack`
    open the same rectangle, bit for bit, so "a clip that holds the
    viewport is no clip" cut nothing for such a scrollable — overflow
    escaped an explicit clip (a live layer's content is captured for
    exactly its box). A layer's content is now drawn for a *sentinel*
    viewport: the one it is given grown by `SENTINEL` = 1/16 logical px
    (`layer_context::sentinel`, in `Layer::draw_own_plane`). A layer
    opened over it is a pass-through; a clip cut to a widget's bounds is
    something else. A layer is a pass-through only when its bounds *equal*
    the sentinel, every edge within half the margin — slack for rounding
    through the transformation the bounds are compared in
    (`layer_context::passes_through`, decided as the layer opens) — and
    each pass-through is left out of the clips a member is cut by
    (`renderer.rs`, `clip_since`). Containment, the first rule, took any
    clip holding the sentinel for a pass-through: a custom widget 20 px
    square clipping its child to 80 px about it hid the child drawn
    directly and let it show inside a layer (review finding 3;
    `an_explicit_clip_larger_than_the_viewport_clips`). 1/16 is a power
    of two: the grown edges, and the half-way test, are exact in `f32` for
    coordinates below 2^18 (one unit in the last place reaches 1/32
    there), and it is far below any device pixel. The sentinel stays
    inside luminate: the renderer opens a pass-through layer over its
    bounds shrunk back by the margin (`renderer.rs`, `start_layer`, which
    recognises it with `layer_context::passes_through` against the frame's
    sentinel carried to root space), so no scissor, texture, display list
    or replay sees it; hit testing does not go through `draw`. What it
    widens is only what content is told is visible: a widget straddling
    the box by less than 1/16 px is drawn rather than culled. A clip that
    iced cuts to the viewport before luminate sees it (a scrollable larger
    than the box: `bounds ∩ viewport` is the sentinel) is taken for a
    pass-through: what it would cut past the viewport is not known. Tested
    on both
    backends (`tests/review.rs`,
    `viewport_sized_clips_clip_and_pass_throughs_do_not`): a scrollable
    exactly the box cuts the overflow; a `Stack`, a `Stack` inside a
    column and a container, and `float` at rest do not; nested layers each
    tell their own; each with the box live (its content captured for its
    box) and not. With the content drawn for the plain viewport the live
    scrollable lets the overflow through; with every layer counted as a
    clip, the `Stack` cuts it. The differential test toggles `A`'s
    content in a scrollable exactly its size (`a_scroll`).
  - *A wgpu batching fix found on the way.* Composites in one batch keep
    their 560-byte uniform blocks at dynamic offsets that must be
    multiples of `min_uniform_buffer_offset_alignment`; the stride was the
    larger of the two (560), which fails validation from the second
    composite on — reached once glass drew several parts of one pane. It
    is now the block rounded up to the alignment (768 at 256; the block
    is 304 bytes since clips moved to their own storage, 512 at 256).
  - *Pyramid budget.* At most 64 MiB of reductions per layer
    (`PYRAMID_BUDGET`: 64 areas at half resolution, about a thousand at an
    eighth), on top of the 64 tiles; past it the least recently used areas
    lose their finest reductions first (`node::evict_areas`), so a coarse
    tile built again re-reduces from what is left or draws again. The cost
    of a level-L tile built from nothing is still about `4^L` area draws;
    the pyramid makes that a one-time cost per region and content.
  - *Linear light, premultiplied.* (Written when the default build had
    `web-colors`, which D60 removed: wgpu caches are now `Rgba8UnormSrgb`
    holding `encode(c·a)`, decoded and encoded by the hardware, and the
    GPU halving averages decoded values; see `reduce.rs`. The byte path
    below is the software backend's, and the shader's on a plain unorm
    texture.) The software backend stores iced's sRGB-encoded colours
    premultiplied after encoding (`encode(c)·a`;
    `iced_tiny_skia::engine::into_color` hands iced's colours to tiny-skia
    unconverted). A halving
    un-premultiplies (rounded integer division), decodes through a table
    of 16-bit linear values, averages, and encodes by searching the table
    for the byte whose linear value, premultiplied by the average alpha, is
    nearest — integer arithmetic throughout, in Rust (`reduce::average`)
    and in WGSL (`shader/reduce.wgsl`): byte for byte the same on both
    (`the_gpu_halves_byte_for_byte_as_the_cpu`, random premultiplied input,
    odd sizes, offsets). A gamma-corrected build (`Rgba8UnormSrgb` on
    wgpu) averages the hardware-decoded linear premultiplied values
    instead; the software backend stores web colours in either build, so
    there the two cannot agree bit for bit.
  - *Members prefiltered.* A member drawn from one texture into a coarse
    tile of a group surface is composited from a level of its own texture
    halved (the same `reduce`) as many times as its texels are finer than
    the tile's, measured by the largest stretch of its map there
    (`node::mip`, kept per member until it records again).
  - *Extreme extents (the tile-overflow class).* Everything about a
    layer's grid is bounded by construction, from twenty thousand pixels
    to `f32::MAX`. (1) The grid a layer's tiles are addressed on has at
    most `2^24` texels a side (`geometry::MAX_GRID_TEXELS`, the last
    integer `f32` counts exactly). The cap applies to what is addressed,
    never to what is shown: `composite_geometry` keeps the layer's own
    resolution whatever its extent, and a tiled layer longer than one grid
    addresses the window of its grid around what was last in view
    (`node::addressed`, aimed by `node::aim` when the view leaves it), in
    whole blocks of `2^20` texels from its corner (`window_around`), so a
    window moves only when the view crosses a block and a move starts its
    tiling over (its keys name other cells). Content far from the view,
    however far, never lowers the resolution of what is in it. The window
    is coarser only where what is shown has no finer detail to give:
    halved level by level while `f32`'s spacing at the window's farthest
    coordinate is wider than a texel (layout itself is no finer there), and
    fitted to one grid (`addressable_scale`, rounded up so it reaches the
    far edge) when the view itself is longer than a grid. Before, the whole
    layer was recorded at `2^24` texels over its extent: a small on-screen
    checkerboard followed by a 10¹⁰-unit spacer in the same layer lost its
    black pixels (`tests/far_content.rs`); before that, the texel count
    saturated at `u32::MAX` and content past 4.29·10⁹ texels was never
    tiled. (2) A group surface grown to a far member, or over a layer
    longer than a grid (`surface_picture`), keeps the layer's resolution
    and is tiled over the same kind of window of the grown extent around
    what is in view, in blocks of `2^20` texels (`SURFACE_WINDOW_TEXELS`),
    the tile's place hashed into its stamp since keys then name other
    rectangles. Its near edges are moved out to the texel grid of level 4
    (`aligned`, 16 texels): an overflow to the left or the top, off
    screen, shifted the surface's coarse texels by an odd number of units,
    and a minified view of the layer showed other pixels. Not to the
    coarsest level's (`2^14` texels): that moved the surface's tile
    boundaries by up to a tile, and an ordinary overflowing group recorded
    15 surface tiles for 9 (`tests/propagation.rs`). Instead, every level's
    texels are anchored to the layer's corner, independently of where the
    surface starts (round 7): a surface's grid keeps the layer's extent it
    grew from (`Picture::grown_from`), each tile's texture has its near
    edges moved out to its level's texel grid from the layer's corner
    (`anchored`, less than one texel of the level, its far edges kept
    whole texels), and the rectangle the compositor reads that grid from
    has its near edges moved out the same way (`grid_rect`:
    `geometry::tile_window` finds a tile's texels by whole-texel offsets
    from it). Tile keys, owned parts and so tile boundaries and counts are
    unchanged (propagation still uses 9 surface tiles). Two more inputs
    the surface's extent fed: the coarsest level of the surface's quadtree
    was its grid's own (the first level one tile covers), so how far the
    members reached capped the level a minified view got (a surface 43
    tiles wide drew a view needing level 7 at level 6, one reaching
    farther at level 7) — a surface's quadtree now starts at
    `MAX_TILE_LEVEL` whatever its grid (a level past the grid's own is its
    one tile there; a layer's own quadtree keeps its extent's levels, past
    which its tiles would only blur); and the grown extent was a
    `Rectangle`, whose far edge `f32` rounds to its spacing at the near one
    — a member 6·10²³ units to the left cut the window at `x = 0` and the
    view lost its content — now kept by its edges in `f64`
    (`overflow_edges`, `Edges`). Minified 32 to 8 192 times
    (levels 5 to 13; level 14 needs a scale below `1e-4` at a scale factor
    of 1, which hides a layer by design), a member moved off screen to the
    left, up or both by any amount up to 3·10³⁸ shows the view as moved
    just off screen (`far_content.rs`, both backends). Before, a member
    3·10¹² units out overflowed `i32` in `visible_tiles` (a panic in debug,
    nothing drawn in release). (3) Cell, edge and texel arithmetic is
    `i64`/`f64` (`tile_of`, `record_tiles`), each edge the exact grid line
    rounded once — before, a coarse tile past `2^31` texels overflowed
    `i32` in its assembly. (4) The open ends of the part a tile owns are
    relative to the layer (`open_edge`: 64 extents past it, finite): the
    fixed ±10⁶ before dropped content past a million units, and a last
    tile starting past it had `left > right`, which the shader took as "no
    test" (double-drawn gutters) and the resampler as "nothing" — the
    backends diverged. The uv the shader is given is clamped to `±10⁶`
    layer lengths, so it is finite for any layer. (5) A view of a far part
    of a layer narrower than `f32`'s spacing there collapses to a point;
    its preimage is then the bounds of its corners' images grown to the
    next `f32` (`corners_mapped`), not nothing. (6) Scales are clamped at
    `f32::MIN_POSITIVE`, not `f32::EPSILON`, which had shrunk the tiles of
    a coarse grid a million times and left most of it unreachable. (7)
    Glass reads only the cells of the layer's extent (`cells_over`: a pane's
    preimage far or huge overflowed `i64` or iterated without end), and
    judges a level by at most 4 096 cells (`GLASS_JUDGED_CELLS`); over a
    layer longer than a grid it reads the window of it around what the pane
    sees, at the layer's resolution. (8) The software resampler clamps a
    sample to a grid narrower than one texel at that texel (a layer far
    thinner than its coarse texels): it panicked on `clamp(0.5, 0.49…)`.
    (9) Round 8, one texture or tiles: whether a group is drawn from one
    surface texture or in surface tiles depended on whether one texture
    holds it with its overflow, and one texture is read at full
    resolution, so a minified group aliased while the same group with a
    member far off screen was drawn prefiltered (a sixteenth: 561 pixels
    of 10 800 differed). A group is now drawn in surface tiles wherever
    the tiles it would show are coarser than full resolution anywhere
    (`surface_minified`: the tiles `surface_tiles` would choose), whatever
    its overflow; one texture only ever holds a group drawn at full
    resolution, where it and its tiles read the same texels with the same
    weights. `tests/overflow_cut.rs` (both backends): small and far
    overflow, up and up-and-left, from ×1.5 to a sixteenth, a scale
    animation from ×1 to an eighth and back frame by frame (the frames
    that change path included), and two perspectives — every pixel alike;
    `far_content.rs` extends its property to a small group (24 seeded
    cases: a member painting nothing moved 10⁴ to 3·10³⁸ left, up or both,
    ×2 to ×0.45 of `unit`, against the member moved 40 units), and checks
    the paths taken. The same rule, everywhere a texture is minified: a
    group flattened as a plane of a 3D context goes to surface tiles when
    minified (`collect`, `surface_minified` with `keeps`); a layer with no
    members drawn from one texture is prefiltered whenever it is minified
    (`mip`, on screen as well as into a coarse surface tile — the
    `PREFILTER` flag is gone), at the finest level any visible point needs
    (the stretch at the visible part's corners and centre, the largest of a
    homography's over a rectangle being at a corner), and at full
    resolution when what is in view reaches the eye's plane (a corner there
    has no stretch to measure and is magnified without bound: dropping it
    picked a coarse level for a layer magnified where it was hit,
    `transform3d.rs`'s reviewed diagonal cut); and a tiled layer's
    quadtree starts at its grid's coarsest level or, where the view needs
    it, at the coarsest level any visible point needs (`coarsest_needed`),
    so a layer too large for one texture is no longer left at its grid's
    coarsest level (a 1 749-unit layer stopped at level 1 and aliased at a
    fifth; `tests/extremes.rs`' 20 000-unit layer seen whole stopped at
    level 5 for the level 8 its view needs). Starting every layer at
    `MAX_TILE_LEVEL`, as a surface does, cost 216 cells looked at per frame
    for 108 in the same view (its per-frame budget is 40 000); it now
    starts where the view needs. One texture and tiles
    agree up to level 4; past it a tile is assembled from areas drawn two
    levels finer and differs from the exact reduction (`docs/known-issues.md`).
    And the backends sample alike: the software resampler read a tile's
    gutter past the layer's grid where the shader clamps Catmull-Rom's
    taps to the grid (`reconstruct_at`); it now clamps as the shader does
    (`resample::catmull_rom_taps_stay_in_the_grid`). That was not all: a
    Catmull-Rom lobe rings past its own alpha at an edge into
    transparency, and the software backend held each channel to the alpha
    (`write_straight`) where `wgpu`'s target clamped it to one only, so a
    channel past its alpha brightened the background — up to 20 levels at
    a layer's edges. Both now hold the sample to a premultiplied colour
    before its coverage scales it (`fs_main`, `write_straight`).
    `overflow_cut.rs`' `backends_clamp_catmull_rom_alike` compares the
    backends with a cut and without, bilinear and Catmull-Rom, on content
    whose edges are whole units (iced's backends rasterise quads meeting at
    a fraction differently, which no composite can make alike). *The cut*
    (round 8): a group surface's composite carries the shape the group
    paints, `Composite::cut` (`geometry::Cut`): its own extent and each
    member's footprint cut by its explicit clip (`node::painted_shape`),
    as up to 8 rectangles by their edges in `f64`, in the layer's space —
    past 8, the two whose union adds the least area are merged, a rule of
    what is painted alone. Both backends ramp each rectangle's edges as a
    quad's (a device pixel wide) and take the largest coverage
    (`cut_coverage` in the shader, `Cut::coverage` on the CPU), in place
    of the quad's own edges, and read the texture past the layer's grid
    as recorded there (its gutter) instead of clamped to the grid's last
    texel. Before, both the ramp and the clamp were where the surface's
    texture ended: a member far up whose footprint was wider than the
    layer moved the right edge out, and the coarse texel straddling the
    layer's edge showed past it (24 to 66 pixels a frame). Clipping is now
    independent of where the surface's texture or its tiles end and of how
    far it overflows (`overflow_cut.rs`'s `far_edges`, both backends). A
    rebased far tile (`draw_tile`, past `2^16` texels) has the cut moved
    to its corner in `f64` and held within two tiles of it
    (`Cut::moved`), as the layer's rectangle is. The cut rides in the
    composite's uniform: `Params` is 448 bytes (8 rectangles and their
    count in `sampling.y`). Not cut: a group flattened as a plane of a 3D
    context (its pieces go through `ContextPlane`, not `Composite`) and
    glass reading a group's surface, which still end where the surface's
    texture does.
    *Precision.* The composite resolves a layer's texel to
    `|x|·scale·2^-24` at `x` units from its origin — on both backends, by
    different arithmetic (a homography from the fragment's position, an
    affine map), so past `2^16` texels they rounded apart, and past `2^23`
    a pixel's centre `x.5` itself rounds: a one-pixel checkerboard twelve
    million pixels along was drawn a pixel off, differently on each
    backend. There, under a 2D map without a warp, a tile is composited
    from its own corner (`node::draw_tile`): the map composed with the move
    to it in `f64` (and in `Placed::new`, a product of translations past
    `2^16` in `f64`), the rectangles measured from it, the layer's cut to
    two tiles around it with its real edges kept. Near the origin, under
    perspective or a warp, the layer's own arithmetic is kept bit for bit.
    What stays: iced's own layout is `f32` (a coordinate of 10¹² is a
    multiple of 131 072), and a layer recorded coarser than its view
    magnifies its texels, so where iced's backends rasterise an edge
    differently — two quads meeting at a fraction of a pixel, tiny-skia
    letting the background through (`iced_draws_quads_meeting_at_a_fraction_differently`)
    — the magnified texel shows it. *Tests* (`tests/extremes.rs`, both
    backends): a square of four stripes 2·10⁴, 3·10⁹, 10¹⁰, 10¹², 10²⁰, 10³⁰
    and 3·10³⁸ long, at its far end at full and half size, across a stripe
    boundary, at its far corner and as small as a layer is drawn (a uniform
    scale below `1e-4` is singular, hidden by design): every pixel the
    stripe, background or — where `f32` cannot place an edge — a blend of
    its neighbours and the background (as coverage blends them, or, since
    round 8 draws the view seen whole at the level it needs, as a
    prefiltered level does: linear-light averages interpolated in the
    texture's encoding and laid over the background); at most 40 000 cells looked at, 64
    tiles recorded and 20 736 areas drawn per frame; the backends within
    2/255 wherever the content is placed exactly. A group with a member
    3·10¹² out shows its own content at full resolution.
    `tests/far_content.rs` (both backends): the reviewer's case — a
    one-pixel checkerboard and a 10¹⁰-unit spacer after it in one layer —
    shows every pixel as the checkerboard alone does, alike on both
    backends; a property test adds far content of 32 seeded shapes (reach
    10⁴–10¹⁰ or up to 3·10³⁸, across, down or both; empty, a square at its
    end, a member laid out there, a member moved there by its transform)
    to a layer viewed at ×1, ×2, ×0.5 and ×1.5, and every pixel equals the
    same content a short way off; a member overflowing off screen to the
    left keeps a minified view's pixels. Unit tests
    (`node/extent_tests.rs`) cover the grid, the edges, the cells, the
    open ends, the glass cells and the window: its resolution is the
    layer's for an ordinary view whatever the extent, it holds the view on
    the layer's texel grid, and is coarser only for a view longer than a
    grid.
  - *Seams.* Each tile is recorded with a 4-texel gutter (`GUTTER_TEXELS`,
    past Catmull-Rom's two-texel reach) and draws only the part it owns,
    half-open, open-ended along the layer's own edges. Edges are computed
    once from their level-0 index, so tiles either side of one, at
    whatever levels, test the same number. A tile is composited as the
    whole layer is — the same projection, frame, mask and eye-plane cut,
    through the layer's rectangle — and reads its own texture through a
    *window* of the layer's texel grid (`Composite::owned`: its edges, the
    layer's rectangle, its texels per unit; `Params::owned`/`window`,
    `Resample::owned`/`window`, `ContextPlane::window`): the shader and the
    resampler compute the point, the Catmull-Rom weights and the
    partition from the layer's grid coordinate and only then move the
    texel addresses by the tile's whole-texel offset. Every tile, and the
    layer drawn in one texture, therefore read the same texels with the
    same weights: they are equal, bit for bit, on both backends
    (`tests/seams.rs` asserts exact equality). Where levels meet, each side
    reads its own level; nothing overlaps or gaps.
  - *The GPU band (root cause).* Before this, wgpu differed from the
    layer in one texture by up to 2/255 in a band beside tile boundaries
    (3/255 on a morph's transitions). Measured cause, two parts: (1) the
    composite read the texture through a coordinate *interpolated* over a
    primitive with fractional device corners, which the rasteriser snaps
    to its sub-pixel grid (`subPixelPrecisionBits` = 8 on the Intel,
    NVIDIA and llvmpipe adapters here): a primitive is drawn up to 1/512
    px from where its projection assumed, so two primitives on one map (a
    tile's and the layer's) read points up to 1/256 px apart, which a
    Catmull-Rom of a one-pixel pattern (slope 357 levels per texel) turns
    into 1.4 levels per axis. Drawing every primitive on whole device
    pixels (`renderer::visible`) made the 0° case exact; computing the
    point from the fragment's own position (`@builtin(position)`) instead
    of an interpolated `uv` removes the dependence on the primitive
    altogether. (2) Hardware bilinear filtering rounds its weights to
    `subTexelPrecisionBits` (8) at a coordinate it normalises by the
    texture's size, so the same point read from textures of other sizes
    could round apart (seen on all three adapters, 87–533 pixels of a
    turned layer at ≤ 2/255; llvmpipe exact only when unturned). The
    composite and context shaders now read texels with `textureLoad` and
    weigh them in `f32`, as `resample.rs` does. With both, every seam,
    warp, morph and group test is exact on wgpu.
  - *One sampler, no fast path (D65).* `textureLoad` with `f32` weights
    is THE sampler on wgpu (16 reads for a Catmull-Rom pixel in general, 4
    for a slide, 1 at rest; each column and row found once), for every
    composite: a texture that is all of its layer and glass over a whole
    derivative included. Until takeover 36 such a texture was read through
    the hardware's bilinear filtering under a 2/255 contract; with D60's
    sRGB textures the hardware filters decoded values and its quantised
    weights (1/256 a texel) were amplified near black by the encode's slope
    (4 levels on Intel), so that path was removed rather than its bound
    raised. A fast path may come back only with a predicate that PROVES
    equality with this sampler. The only shortcut kept is the exact
    whole-texel copy (D52.3). Checked by `tests/sampling.rs`: every read is
    a store of an independent `f64` model of the sampler on the stored
    texels, and a layer in one texture equals the same layer in tiles byte
    for byte (dark ramps, near-black contrast, translucent edges,
    fractional placements, scaling, rotation, perspective; both kernels).
  - *The software editor corner.* A tiled text editor differed by 4/255
    at its border's rounded corner: `iced_tiny_skia` draws a quad that is
    not within its clip through a clip mask (`engine.rs`:
    `!physical_bounds.is_within(&clip_bounds)`), and tiny-skia's masked
    pipeline anti-aliases the corner differently (247 → 251), with no
    luminate code involved (`iced_tiny_skia_draws_a_clipped_quad_differently`).
    A tile always clips the editor; a reference editor that overflows a
    clip too is equal to the tiled one exactly.
  - *Planning, recording, eviction.* Before the scene is drawn,
    `node::plan` walks the retained nodes with primitives off: each tiled
    node notes the tiles its visible transformed region needs (viewport
    and clip carried back through the map, cut at the eye's plane, plus a
    tile's margin) and, if one is missing or stale, marks itself pending.
    The layer's `prepare` then records exactly those
    (`Layer::record_tiles`) and drops the rest; the root plans again, so
    tiles exposed or invalidated this frame are drawn this frame. A
    content change bumps the tile version (every tile is stale) and is
    followed by one draw of the content with primitives off so that layers
    inside join as members.
  - *One logical layer; group surfaces in tiles.* Transform, clip, order,
    hit testing (the layer's own map) and invalidation are the layer's. A
    tiled layer that must be one picture — opacity with members, corners,
    warps, a flattened plane in a context — keeps its group surface in
    tiles of the same quadtree (`node::surface_tiles`): each its own tile
    copied texel for texel (warped: every own tile that lands in it) with
    the members composited over, in its own space. A surface tile is
    recorded when it comes into view, its content stamp changes (the
    tile version and the members' placement — not which own tiles happen
    to be recorded), or a region a member changed meets it (see *Regions
    through every ancestor*), so a scroll records only what comes into view
    (`a_scroll_records_only_new_surface_tiles`); tiles out of view are
    dropped. The group opacity is applied per surface tile, which the
    partition applies once to every pixel, so even under extreme
    perspective the group is one group, at the levels its distance allows.
    The stamp is per surface tile (`node::surface_stamp`): the content
    version, the group's perspective (and its origin), and of each member
    landing in the tile its identity and placement — for a tiled member
    also which of its recorded tiles land in the tile. A member tile recorded elsewhere re-records nothing here
    (`a_member_tile_rerecords_only_the_surface_tiles_it_lands_in`: one
    record where a whole-surface stamp made three); a perspective change
    re-records what it moves (`a_tiled_group_follows_its_perspective`).
  - *Glass over a tiled layer.* The blur runs across the tiles, in the
    frame the pane is drawn (`node::draw_frosted_tiled`, reached from both
    backends' `draw_frosted`): the pane's device rectangle is cut into
    parts of whole device pixels whose inputs fit 1024 texels; each part's
    input is the layer's flattened picture — its tiles copied texel for
    texel, its members over them — over the part's footprint in the layer
    and a gutter as wide as the whole filter reads (since item 4,
    `FrostPlan::reach` of the shared kernel; a part's input starts on a
    multiple of the chain's coarsest reduction block, `FrostPlan::block`, so
    its reductions fall on the layer's — see `docs/design/filter.md`),
    placed as the layer is (`TextureRenderer::note_placed`),
    blurred as any source and composited clipped to its part. No texture
    holds more than a part; there is no lag. *Cells, levels, reuse:* the
    inputs are cells of a grid anchored at the layer's corner, in its own
    texels, at one of several levels — a cell side `S` of a power of two
    texels from 64 to the largest whose input (the cell grown by a slack of
    `S/8` each side, one downscale block `d` and the gutter `g`) fits,
    `1.25 S + 2(g + d) ≤ 1024`: 512
    for an ordinary blur, a possible level, not a constant
    (`node::GlassPlan`). The pane's footprint `F` (its preimage in the
    layer, gutter included, in texels) asks for the smallest `S ≥ F`, so
    that it meets at most two cells along each axis — up to four in all: a
    small pane over a grid corner still needs four, and the gutter makes
    `F` larger than the pane. Of that level and its two neighbours, the
    pane takes the one that records least now (cells whose input is kept
    under an unchanged stamp cost nothing), then the one whose cells were
    used last, then the ideal one: a hysteresis kept in the cache, not in
    the pane, so a pane resized back and forth across a boundary stays on
    the cells it has, and two panes reading the same cells with the same
    blur share them (the key is the level, the cell, the gutter and the
    downscale, on the source layer's node). Recording is bounded by the
    ideal level's cost, `4 · (1.25 · max(64, 2F) + 2(g + d))²` texels. The pane
    is then cut, in whole device pixels, into parts whose pixel centres'
    preimage lies in one cell grown by its slack — under a rotation or a
    perspective, parts along a cell edge get smaller (see *Any level under
    any minification*) — and each part is composited from its cell's
    blurred input, clipped to the part. An input
    is kept (`Node::glass_inputs`) under a stamp of its footprint and size,
    the layer's map to the device, its picture, and the content stamps of
    the tiles and members over the footprint (`node::glass_stamp`), and
    re-recorded — so re-blurred, as the blur cache keys on the source
    epoch — only when that changes; unused, it is dropped after 16 glass
    draws over the layer. Tested (`tests/glass_cache.rs`, both backends):
    a static pane re-blurs nothing after its first frame; a member change
    under one cell re-records and re-blurs that one; a moved pane records
    only the cells it newly needs, on the level it keeps, and moved back
    nothing; a 16 px pane records one 64-texel cell, 11 088 texels, under
    its bound and under half a cell of the fixed 512 grid (the fixed grid
    forced: 50 400, failing); a pane resized between sizes that ask for
    128 and 512 keeps one level, records nothing after the first two
    sizes, and matches the uncached picture (every input recorded every
    frame, same cells) exactly; two panes in one place record and blur
    what one does, two overlapping their cells' union (keyed per pane:
    6 against 4). An earlier rule without the recency tie-break flipped
    level every frame (`[128, 512, 128, …]`).
  - *History never changes the picture; every level is the same picture.*
    Round F left the narrow pane after a resize history 1/255 off the same
    pane in a fresh window. Not state between frames: a minimal
    reproduction (one pane, radius 6, three frames; then a wider frame
    first) showed the fresh window on 128-texel cells and the other on the
    512 it kept, and the difference was the level — at radius 2 (no
    downscale) the two levels agreed, at 6 (downscale 2) 627 pixels were a
    level apart, scattered over the pane, not along cell edges. Two
    mechanisms, one per backend, both "a texture's size enters the
    arithmetic":
    - *CPU: normalised coordinates.* A pane read each input in its own
      `0..1` coordinates, `u = (x − region.x) / width`, then texels
      `u · size`. The same layer point gets other float roundings in a
      208-texel input at 86 than in a 600-texel one at −2: in `f32`, 108 of
      200 pixel columns of this pane land on different fractional texel
      coordinates (e.g. 7.2500005 against 51.25), and the bilinear weights
      round a level apart where a value sits near a half.
    - *GPU: filtered taps in the blur chain.* The halving and Gaussian
      passes fetched through the sampler, whose sub-texel weights are
      rounded at a coordinate normalised by the texture's size; the same
      texels blurred in textures of other sizes came out a level apart
      (with the CPU fix alone: still 582 pixels).
    The fixes: every glass input is a *window* of the layer's texel grid
    (`TextureRenderer::note_window`: its first texel's offset and the
    grid's size), placed over the layer's whole extent, so a pane reads it
    exactly as it reads the layer in one texture — the same normalised
    coordinate for every input, then the grid's texels minus a whole
    offset (the composite shader's and `Resample`'s existing `window`, used
    for tiles); and the GPU blur chain reads by integer texel coordinate
    with `f32` weights (`textureLoad`; the halving is the 2×2 box, a
    partial block averaging the texels it has, as the CPU's). Now, on both
    backends: the pane after the resize history equals the fresh window
    exactly (`resizing_across_a_level_does_not_thrash`); the same pane
    forced to 64-, 128-, 256- and 512-texel cells (12, 4, 2 and 1 cells)
    gives one picture, byte for byte, equal to the level a fresh window
    chooses (`every_level_gives_the_same_picture`; without the window,
    1/255 at 1 335 pixels on the CPU); and glass over a tiled layer equals
    the same over the layer in one texture exactly (`tests/glass_tiles.rs`,
    tolerance 0, where it was 1/255 at 7 776 pixels on the CPU and 4 788
    on NVIDIA; the old blur shader alone brings 4 752 back on NVIDIA).
  - *Any level under any minification.* A pane reads its backdrop at
    pixel centres (one bilinear read of the blurred derivative per pixel),
    so a part of the pane needs the input around the preimages of its
    pixel centres, grown by that read (one downscale block, which the
    input now holds past the slack) and the blur's reach (the gutter). The
    part-cut tests the centres' preimage, not the pixels': a one-pixel
    part is one point, inside the cell it is drawn from, so the cut ends
    at any minification and needs no slack for it; the level no longer
    depends on a pixel's preimage. (The old cut took a one-pixel part's
    cell from its centre too, which by the same argument was already
    correct; it is now the rule, and tested:
    `a_minified_layer_reads_alike_at_every_level`, a layer at a sixteenth
    — a pixel spans 16 texels, twice the 64-texel level's slack — gives
    the same picture at 64 as at 512, on both backends.) Against the same pane over the
    layer in one texture: within 1/255, measured on both backends (a 1 300
    px pane in parts over a 4 000 px layer; 7 776 pixels differ by 1 on
    the CPU, 4 788 on NVIDIA — the derived blur textures are of other
    sizes, so their normalised reads round apart), no column of
    differences along a part's edge; without the gutter, 164
    (`tests/glass_tiles.rs`).
  - *Cost.* iced 0.14's `text_editor::draw` and `canvas::draw` ignore
    their viewport argument (`_viewport`), so each tile recorded costs
    the widget's whole draw; the backend's clip to the tile keeps the
    result exact. Tests check both widgets draw every tile at its own
    translation (`tests/tiles.rs`).
- **Invalidation.** Versions: a surface is rebuilt when the sum of its
  subtree's versions changes (props, attachments, own textures, lists),
  so a perspective change inside a group re-composites it.
  `ancestors.rs` remains for widgets that bake content into a texture
  (a gradient fill, by its own region).
- **Glass.** The store maps a layer's cache to its flattened picture
  (`TextureRenderer::note_flattened`); entries die with their textures
  (`Entries::trim`). A context read by glass is drawn into the surface over
  its device rectangle, one texel per pixel.
- **Pager and ContentStack** wrap each page in a `Layer` when converted to
  an `Element`, live at rest (display-list replay where the content can be
  kept and the map is expressible; otherwise a texture, or tiles): a
  pager's page is recorded while it slides (it moves by layout); a content
  stack's slide offset is a translation retained on the page's node
  (`Node::carried`, set by `cached::carry`), composed into its picture and
  its members', so a slide only re-composites — no reach, no walk of the
  tree (`a_content_stack_slides_inside_a_layer_without_traversing_anything`
  counts content draws: zero). Layers inside pages are members of the
  page's layer.

## Review of the retained scene (state transitions)

An outside review found fourteen faults; each is reproduced by a test that
failed first (`tests/review.rs`, unit tests in `clip.rs`,
`texture_cache.rs`, `record.rs`, `hash_gpu.rs`), on both backends, and
fixed:

1. A resting content-stack page past the first was culled before its
   carried translation applied (`Layer::draw_live`): the clip is now
   computed through the carried map.
2. A member invalidated by its own content's `update` was checked before
   it: the layer is marked for reaching again after the content update and
   the automatic invalidation (`Layer::update`).
3. A flat live layer flattened into a context drew its texture, which a
   live layer may not hold: its list is recorded into it first
   (`build_flat_surface`, `build_surface`).
4. A morph's frame and a clip that do not meet gave "no clip": an empty
   intersection, or a frame wholly behind the eye, now discards the plane
   or the composite (`collect`, `render`).
5. Glass over a layer with members read only its own plane until a read
   had registered demand: the flattened picture is built when a pane asks
   (`flatten_for_glass`), and how a layer draws no longer depends on
   whether glass reads it.
6. Overflow: a group's surface (and a flattened plane) holds the members'
   footprints, cut by their explicit clips (`overflowing`); live drawing
   cuts only its own plane to its box. A group in tiles, or one whose
   surface with its overflow is past one texture, tiles the grown extent
   (`surface_picture`, `draw_surface_tiles`). A live layer with members
   stays live. Measured on wgpu (a trace of the layers handed to iced in
   one frame): the root composite; the live replay's layer over the window
   holding its quads; inside it an *empty* layer of the live layer's box
   (iced's `Stack` opens one per child after the first, and the child, a
   member, draws nothing in place); then the member's and the later
   sibling's composite layers over the window. The member came out cut to
   the live layer's box and the sibling not drawn at all. The cause is in
   `iced_graphics` 0.14, `src/layer.rs`, `Stack::merge` (lines 143–198):
   scanning down from the top for a run of mergeable layers it skips empty
   ones (163–167), accepts a layer whose end level is at most the run's
   start level and whose bounds equal the run's (171), and records
   `target_index = current` *before* `current -= 1` (175–179) — the index
   one above the layer it accepted. The run is merged into that layer
   (188–193), which keeps its own bounds (`iced_wgpu` 0.14 `src/layer.rs`
   `merge`, 383–389, appends contents only). When the layer above the last
   one accepted is a skipped empty layer, the run takes that layer's
   bounds: `iced_wgpu` then scissors each primitive to its layer's bounds
   (`src/lib.rs` 471–480 and 546–549) and draws only those meeting it.
   Without empty layers the destination is always a layer of the run, of
   the same bounds, and a merge keeps the paint order: the levels are
   quads 1, triangles 2, custom primitives 3, images 4, text 5
   (`iced_wgpu` `src/layer.rs` 334–381), a merged layer draws them level
   by level (`src/lib.rs` 482–655), and the condition at 171 admits only
   a lower layer whose levels all come at or before the upper one's.
   So the renderer never hands iced an empty layer (`renderer::Opening`):
   a layer, and the transformations opened inside it, reach the backend
   when something is first drawn in it, and a layer closed with nothing
   drawn is dropped — it would have drawn nothing. Ordering then depends
   on neither equal bounds nor merging (`renderer::iced_merge` pins the
   merge behaviour above with iced's own `Stack`; `tests/review.rs`
   `a_live_layer_with_members_stays_live` and
   `overflow_survives_opacity_and_live_drawing` fail on wgpu with empty
   layers handed through).
7. Glass kept reading a layer's tiles after it left them: registrations
   are renewed every draw (2D and in contexts) and dropped when the
   strategy changes (`note_for_glass`).
8. The GPU hash of an sRGB texture rounded decoded values: it encodes them
   again and hashes the stored bytes; every one of the 256 levels round-
   trips (tested on NVIDIA, Intel and llvmpipe).
9. Intersections past 16 vertices were dropped. They were then enclosed
   in a polygon of at most 16 (a superset); now a clip keeps every vertex
   (see *Clips* above).
10. `Snap` read nearest on the CPU and one bilinear tap on the GPU: both
    read the bilinear tap now (`Kernel::for_filter`).
11. A tiled member compared its tiles against its list's key and stayed
    stale for ever: tiles are compared with what they record under.
12. Structural commands were dropped from a display list while primitives
    were off: layers and transformations are kept regardless
    (`keep_structure`).
13. Region damage and the invalidation flag changed in two steps: every
    transition now takes the damage lock.
14. The software store's area hashes outlived their slots: pruned with
    the slot's liveness each frame.

*Second review* (ten findings; each reproduced by a test that failed first,
in `tests/review.rs` or `clip.rs`, on both backends unless noted):
1. A preserve-3d member's overflow under group opacity was dropped:
   `overflowing` took its bounds for "everything" (`covered` answers that
   for a context or a warp, where any change counts as everything) and
   ignored them. `covered` now gives bounds on request (`bound`): a
   context's planes are each drawn under the map carried there, and a warp
   never leaves its rectangle, so the union of the maps' bounds holds all
   of it (`a_3d_member_overflowing_a_group_shows`).
2. A flattened plane whose surface with its overflow was past one texture
   fell back to its own extent, cutting visible members: it is now drawn
   in surface tiles, as a tiled layer's (`flat_surface_fits`; glass, which
   reads one texture, keeps the extent) (`an_oversized_flattened_plane_
   keeps_its_members`).
3. Containment made any clip holding the sentinel a pass-through; it is
   equality now (see *Pass-through layers* above).
4. A live layer drawn where it is reached skipped its own plane when its
   box was out of view, so its members never joined it: its content is
   reached with nothing drawn then (`an_offscreen_live_parent_shows_its_
   members`).
5. A context's registration for glass outlived the context: forgotten
   whenever the layer is drawn as anything but a context's root
   (`forget_context`); likewise a root's tiled or flattened registrations
   (`glass_follows_a_source_from_3d_to_flat`; the differential harness
   found the second, seeds 7 and 31).
6. `ContentStack` made its pages layers only in `From<ContentStack> for
   Element`: it does so the first time the widget is used
   (`a_content_stack_is_the_same_however_built`).
7. A zero-area polygon (two squares meeting along an edge) made a clip
   covering a quarter along it: `ClipPolygon::new` rejects no area
   (`squares_touching_along_a_diagonal_meet_in_an_empty_clip`).
8. The glass registry of contexts held their planes, and so their
   textures, until glass read a context: it holds a weak reference to the
   root, whose planes go with it (`removed_contexts_let_their_textures_go`:
   15 textures left before, the baseline after).
9. The clip interning table grew with an animation's unique clips (its
   sweep threshold followed the retained size; a replay of the policy
   retains 744 of 1 000, 7 440 of 10 000, 70 304 of 100 000 — the
   reviewer's figures): there is no table. A layer keeps the clip it is
   drawn under while unchanged (`ClipPolygon::reuse`), so an unchanged
   clip keeps its allocation, and nothing else holds one
   (`testing::live_clips`; `dropped_clips_are_freed`).
10. Glass over a context re-recorded and re-blurred its flattened picture
    every frame: it is recorded again only when its planes (maps, clips,
    shapes, textures' contents), extent or scale change, and every pane
    reads that one record (`glass_over_a_static_context_blurs_once`: 10
    blurs in five frames before, none after).
A layer also lets go of its surface and surface tiles a frame after it
stops using them (`Node::release_unused`). The differential harness gained
mutations for each class (B preserve-3d under A's group, a member 3 000 px
away, an offscreen live layer, A preserve-3d with glass, contexts added
and removed, `Element::new` for the content stack) and checks at the end of
each seed: after two settling frames, three frames at rest blur and record
nothing; back at the start, textures held stop changing and stay within
one per layer alive of a fresh window's, and no more than 64 clips live.

*Third round* (on the second review's open points):
- *Unused textures are freed.* The store notes the frame each texture was
  last recorded, composited or read in (`Entries::touch`: a record, a
  composite's view or resample, glass reading its source, a context
  rasterised). A texture marked *evictable* (`TextureRenderer::
  set_evictable`) is freed at a frame boundary once a whole frame passed
  without such a use (`Entries::trim`, `release_idle`) — whether or not its
  layer is drawn, so a content-stack page out of view lets go too. A layer
  marks its own texture evictable when its way of drawing does not keep it
  (live, or tiled) and its surface and surface tiles always (they are
  recorded through `record`, which records again when no texture is held).
  The handle stays valid, the application's own included: with no texture,
  it records again when next drawn. Its own tiles (when it is tiled no
  more; the next tiling starts over, `tiles_released`), prefiltered levels
  and glass inputs, which are reused without recording, are dropped by the
  layer when unused since the frame before (`Node::release_unused`, once a
  frame by the store's frame count). The differential harness checks that,
  back at its start state, a retained window holds exactly the textures a
  fresh one does (it held up to 8 more before; `unused_textures_are_freed`
  checks a group's surface on both backends).
- *Six sweep seeds.* 53 and 88 were the retained textures above. 87 and 113:
  a group's surface records its members in a planning pass first, and
  `render_context` noted that pass's planes — without their tiles' pieces —
  as the context's, for glass and hit testing; at rest only the planning
  pass ran, so glass over the context read one plane of three (measured:
  `planes 1` against `planes 3` in a fresh window). A planning pass notes
  nothing now. 59 and 93: glass over a flattened layer too large for one
  texture read a picture cut to its own extent (and, read in parts, a
  stale input after a region invalidation): see the next point, and the
  glass input stamp now includes the layer's own texture's record when it
  is not tiled.
- *Glass reads oversized flattened layers in parts.* A layer whose
  flattened picture with its members' overflow is past one texture is
  registered as a tiled layer is (`note_for_glass`, `in_parts`): glass
  records its inputs cell by cell over the grown grid (`surface_picture`),
  each from the layer's own texture (or tiles) and its members
  (`draw_flattened`), so the overflow shows (`glass_reads_an_oversized_
  flattened_layers_overflow`; cut to the extent before). The harness can
  place glass over `B`'s overflow with `A` oversized.
- *Clips iced cut to the viewport cannot be told from pass-throughs by
  their bounds.* A scrollable opens its layer over `bounds ∩ viewport`
  (`iced_widget` 0.14 `scrollable.rs:1152`, `visible_bounds`, used at
  1187); `Stack` over `*viewport` (`stack.rs:352`); `float` over its own
  viewport (`float.rs:322`); `container` opens none (its `clip` narrows the
  viewport it hands down, `container.rs` `draw`); `pane_grid`, `text_input`
  and the image viewer open theirs over their bounds, never cut to the
  viewport (`pane_grid.rs:935`, `text_input.rs:634`, `image/viewer.rs:360`).
  When a scrollable's bounds hold the sentinel, `bounds ∩ sentinel` *is*
  the sentinel, bit for bit, and `start_layer(bounds)` (`iced_core` 0.14
  `renderer.rs:14`) carries nothing else; what the scrollable would cut past
  the viewport is gone before luminate sees it. Its content is drawn under a
  translation (`scrollable.rs` 1188–1190) a `Stack` child need not be, but a
  custom widget may open the same pair of calls, so that is no proof
  either. The only exact way is a sentinel larger than any clip (a viewport
  of, say, the box grown by 2^16 px): every clip would then reach luminate
  uncut, at the cost of content culling against the box — a change to the
  agreed design, left for a decision. An explicit clip larger than the
  viewport that a widget opens over its own bounds clips as drawn directly
  (`an_explicit_clip_larger_than_the_viewport_clips`).

*Clip provenance — design (round M, open for decision).* Requirement: an
explicit clip of any size clips a member as when drawn directly; a layer
`Stack` or `float` opens only to order its children clips nothing; content
culling stays as it is (no extra widget traversal, text preparation or
canvas generation). What iced 0.14 gives:
- `Renderer::start_layer(bounds)` is all the renderer learns
  (`iced_core` `renderer.rs:14`). `Stack` passes the viewport it was handed,
  verbatim (`stack.rs:352`); a scrollable passes `bounds ∩ viewport`
  (`scrollable.rs:1152`, 1187).
- The viewport is also what widgets cull by: `column.rs:316,328`,
  `row.rs:305,317`, `grid.rs:336,342`, `container.rs:351`, `pin.rs:228`
  skip children outside it; `canvas.rs:273` ignores it, so a canvas is
  generated whenever its parent draws it.
Options:
- *A finite viewport, however chosen, cannot be exact.* For a culling
  viewport `V` with `|V.x| < |V.w|` (any layer near its own origin),
  every float near `V.w` is `fl(r − V.x)` for some float `r`, so some
  rectangle iced's intersection computes from a widget's bounds equals `V`
  bit for bit; a scrollable whose bounds hold `V` gives
  `fl(fl(V.x + V.w) − V.x)`, which may or may not be `V.w`. Equality
  separates the two only where the coordinates happen to allow it. The
  1/16 px sentinel and any larger finite one only move the boundary.
- *(i) An infinite viewport (`Rectangle::INFINITE`) is exact:* a `Stack`
  layer is then `INFINITE`, and `B ∩ INFINITE = B` for any finite `B`
  (`f32::min` ignores the `NaN` of `−∞ + ∞`), so an explicit clip reaches
  luminate whole; a clip that is itself infinite clips nothing either way.
  But it turns off every culling iced's widgets do in the passes that join
  members (records, captures, live drawing), and it hands widget code an
  infinite viewport: `float` passes it to the application's `translate`
  closure (`float.rs:82,137,156`), and third-party widgets may compute with
  it (a centre is `NaN`). Culling would then have to come from luminate
  alone, which cannot stop a widget's own draw from traversing its
  children or generating a canvas.
- *(ii) Luminate's own `stack`/`float`* could mark their layers through the
  renderer, but the stock `Stack` an application uses would still be
  ambiguous.
- *(iii) An iced change* separates the two meanings: a
  `Renderer::with_stacking_layer(bounds, f)` (default: `with_layer`), used
  by `Stack` and `float` for the layers that only order children, leaves
  every other renderer unchanged and lets luminate's renderer know a
  stacking layer exactly; culling keeps its finite viewport. It needs an
  iced release: a git or forked iced dependency would block publishing to
  crates.io, and `[patch]` does not reach downstream users. Not done
  without the user's decision; until then the 1/16 px sentinel stands,
  with its documented limit.

*Clip provenance — decided (round N).* Every layer the renderer is asked
to open is a clip, but one opened through
`TextureRenderer::with_stacking_layer`, which only stacks what it draws
over what was drawn before. Luminate's `Stack` (`stack.rs`; adapted from
`iced_widget` 0.14's, its API alike) opens its layers for every child
after the first that way — unless asked to clip (`Stack::clip`), when they
are real clips. The renderer marks such a layer as it opens
(`mark_stacking`); `clip_since` leaves the marked ones out of the clips
between a layer and its members. The sentinel viewport, and every
comparison of a layer's bounds with a viewport, are gone: provenance is a
fact the opening widget states, not a guess from a rectangle.
- *The contract.* Stock `iced::widget::Stack` remains usable: its layers
  are clips, and cut overflowing members of an enclosing layer at the
  stack's viewport. Full overflow (CSS `overflow: visible`) needs
  luminate's `Stack`, re-exported from `iced_texture_cache` and
  `iced_luminate` (`stack`, `stack!`, `Stack`). Luminate uses it
  throughout: its widgets, examples and tests. A luminate `Stack` has its
  own tree tag, so swapping it for a stock one rebuilds the subtree, its
  members join again and see the new clips.
- *One viewport for every pass that joins members.* A stock stack's layer
  is its viewport, and a layer's content was drawn for different viewports
  by different passes (a record for its texture's extent, a capture for its
  box, a reach for "everywhere", live drawing for what is in view): the
  member's clip followed whichever pass ran last. Every such pass now draws
  the content for the layer's box (`Layer::draw_own_plane`); the
  differential test's seeds 3, 12, 17 and 28 differed before.
- *Widget audit (iced 0.14).* `Stack` (`stack.rs:352`): stacking only —
  use luminate's. `float`: no luminate replacement, by decision. Not
  floating, it draws its content in place and opens no layer
  (`float.rs:156`–`178`); floating, it draws through an overlay
  (`float.rs:210`–`251`, `overlay`), and opens its layer only in the
  overlay's `draw` (`float.rs:322`, `with_layer(self.viewport)`). Overlays
  are drawn after the widget tree, outside every layer's content pass: no
  layer's members are joined there (a layer inside floating content draws
  as an overlay's own, not as a member), so float's layer never sits
  between a layer and its members and never cuts them. `scrollable` (`scrollable.rs:1187`, `1250`: its
  content and its scrollbars), `pane_grid` (`pane_grid.rs:935`, a dragged
  pane), `text_input` (`text_input.rs:634`, its text), the image viewer
  (`image/viewer.rs:360`) and `hover` (`helpers.rs:839`): real clips, cut
  members as drawn directly. `container` opens none (its `clip` narrows the
  viewport it hands down); `combo_box`, `pick_list`, `tooltip` and menus
  draw in overlays (outside layers' content passes); `Element::explain`
  (`element.rs:501`) opens an infinite layer, which clips nothing.
- *Tests* (`tests/review.rs`, both backends, live and not):
  `only_luminate_stacks_pass_through` — luminate's stack lets overflow
  through, a stock one cuts it, a clipping luminate stack cuts it; explicit
  clips equal to and larger than the box clip where drawn directly; a
  scrollable the box's size and nested scrollables cut; overflow of a
  turned member passes a luminate stack and is cut by a stock one. With the
  stacking mark ignored the luminate stack's case fails; with every layer
  taken for stacking the stock one's does. The differential harness swaps
  `A`'s stack between stock and luminate (`stock_stack`).
- *Culling, measured* (`content_out_of_view_costs_nothing_at_rest`): a
  2 000 px column of 40 canvases in a scrollable 100 px tall, the layer in
  tiles or live: at rest no canvas is generated again. The frame a layer is
  first drawn, the passes that find its members (a capture, a reach)
  traverse all of its content, out of view included: 81 and 80 canvas
  generations for the 40 canvases, the same with each pass's own viewport
  — resolved for reporting content by round P below (with iced's stock
  containers, as this test uses, a layer still traverses in full).

*Member discovery via `operate` — analysis (round O, open for decision).*
`Widget::operate` visits widgets without drawing: no canvas is generated,
no text drawn. What it can give discovery, and what it cannot:
- *Membership*: yes. A layer can report itself (`Operation::custom` with its
  state) and every container iced 0.14 ships forwards `operate` to its
  children: `column`, `row`, `grid`, `keyed::column`, `stack`, `container`,
  `button`, `mouse_area`, `pin`, `float`, `sensor`, `themer`, `tooltip`,
  `table`, `lazy`, `lazy::component`, `responsive`, `pane_grid` (and its
  content and title bar), `scrollable`. Leaf widgets (`checkbox`,
  `text_input`, `text_editor`, `toggler`, `radio`, `pick_list`, …) hold no
  elements. A third-party widget that leaves `operate` at its default
  (which visits nothing) hides the layers inside it.
- *The attachment offset*: partly. Layout bounds are known, and a
  scrollable reports its translation (`Operation::scrollable`, the only
  translation `operate` reports). Translations widgets apply only while
  drawing (`float` when floating, custom `with_translation`) are not.
- *The clip chain*: partly. Scrollables report their bounds, so their
  clips are known. Every clip opened only in `draw` is not: a stock
  `Stack`'s layers (clips under the round N contract, over the viewport
  of the pass), `pane_grid`'s dragged pane, `text_input`, the image viewer,
  `hover`, and any custom widget's `with_layer`. `operate` reports a
  stock `Stack` as a container, like a `Column`: nothing tells them apart.
So a member found by `operate` alone — one whose widget drawing culled —
has a known position but, under any draw-only clip, an unknown clip. Its
clip cannot be had without drawing its ancestors, which is the traversal
culling avoids; and a stock `Stack`'s clip is its draw viewport, which
culling changes. Drawing it unclipped would let an explicit clip silently
disappear (against round N's contract); not drawing it would miss a member
moved into view. The decision this needs is in the report.

*Member discovery: culled traversal — decided and built (round P).* The
user chose a widened culling viewport, conservative only, with luminate's
own containers as the only eligible ones (option C of the round P
report: iced 0.14's erased interface cannot tell `column`, `row` and
`grid` from a stock `Stack` — all `Tag::stateless()`, all
`container(None, bounds)` + `traverse` in `operate`, `column.rs:247`,
`stack.rs:217` — and `container`, `pin`, `themer` and `float` hand their
tree tag, state, children and `operate` to their content,
`container.rs:236`–`250`, `float.rs:93`–`107`, so no walk sees them).
- *The contract* (`report.rs`, public). A reporting container announces,
  in `operate`, a `DrawReport` — per child, in drawing order, the steps it
  applies: culled by a box, viewport narrowed to a box, narrowed-or-kept
  (iced's clipping button), clipped to a box, translated — through
  `report::operate`, which calls `Operation::custom` with an
  `Announcement` and marks each child before operating on it. That is how
  the report crosses the erased `Element`: the layer runs its own
  operation (`discovery.rs`, `Walk`) over its content in `update`
  (`RedrawRequested`) and downcasts what `custom` hands it; the
  `DrawReporting` trait is reached only through `report::operate`. A
  `Layer` announces itself and the walk stops there (a member; its
  content is its own). A widget that asks to `traverse` its children
  without having announced a report makes the content *unknown*: every
  stock iced container (`column`, `row`, `grid`, `keyed_column`,
  `container`, `button`, `scrollable`, `stack`, `tooltip`, `pane_grid`) and
  any third-party one; such a layer traverses in full, as before. In
  `draw`, a reporting widget hands each child its viewport through
  `report::hand` and opens a reported clip only through `report::clip` (or
  `clip_to_viewport`, a clipping `Stack`'s). The `Reported` wrapper
  (`reported(content)`, `.clip(bool)`, `.translate(v)`,
  `.forwards_unchanged()`, `.generation(n)`) is the same contract as a
  widget, and does what it reports; it vouches for nothing inside it.
- *Luminate's containers* (`widgets/`): `iced_widget` 0.14's `column`,
  `row`, `grid`, `keyed::column`, `container`, `button`, `scrollable` (MIT),
  copied and changed only in `operate` (the report) and `draw` (`hand`,
  `clip`); iced's style types are re-exported, so a theme styling iced's
  styles these; the scrollable keeps its own `Direction`, `Scrollbar`,
  `Anchor`, `Viewport` (iced's keep private fields). Their models, each
  pinned against the stock widget by `tests/culling.rs`
  (`iced_behaviour_is_pinned`: the viewports a probe child is handed by
  iced's widget and by luminate's are equal):
  `column`/`row` cull themselves by `bounds ∩ viewport`, each child by
  `intersects`, and with `clip` narrow the viewport; `grid` always
  narrows; `keyed::column` culls nothing; `container` draws nothing —
  background included — where its bounds miss the viewport
  (`container.rs:351`) and with `clip` narrows; `button` with `clip`
  narrows where its bounds meet the viewport and hands it *whole* where
  they do not (`button.rs:395`–`396`), without, unchanged — never a clip;
  `scrollable` culls itself, clips its content to `bounds ∩ viewport` and
  translates it by its offset (`scrollable.rs:1152`, `1187`–`1190`), and
  reports the offset; luminate's `Stack` culls itself, narrows when it
  clips, and its clip is the viewport.
- *Selection and the culled viewport* (`Culling::new`). What of a layer's
  layout space is in view (`Node::visible`, not cut to its own extent:
  its members may show past it) is noted each frame where the scene draws
  it (`node::note_visible`, the union over every place it is drawn that
  frame; unknown is `Rectangle::INFINITE`), and for a member the moment it
  joins (`discovery::member_visible`: the parent's, cut to the member's
  clip, carried back through perspective, attachment and composite). A
  candidate is *selected* when a full traversal draws it (its steps
  simulated for the layer's box, conservatively: edges meeting count) and
  its transformed footprint meets what is in view. The footprint is its
  own texture's extent grown by its reach, and its members' — from its own
  walk, or the members that joined it in a full pass, else "anywhere" —
  carried through perspective, attachment and composite, recursively
  (descendant overflow and effect extents). The culled viewport is what is
  in view, widened by each selected candidate's path boxes — every box a
  step tests the viewport against, cut to the candidate's box (holding the
  whole box would hold, say, a whole column) — grown by 1 px for the
  containers' own rounding, cut to the layer's box (so nothing joins that a
  full traversal would not draw). Equal to the box: no culled pass.
- *Clips stay separate.* The culled viewport is a traversal bound only.
  Next to it every pass keeps the viewport a full traversal would hand
  down at the same point (`report::hand` derives both with the same
  function, so they are equal bit for bit to what a full traversal
  computes), and hands the child the culled one cut to it (which makes the
  button's "whole viewport" case exact: an off-view button never hands
  more than a full traversal does). `report::clip` opens the layer for
  drawing over `bounds ∩ culled` and tells the renderer the semantic clip,
  `bounds ∩ full` (`TextureRenderer::with_reported_layer`; `renderer.rs`
  keeps a `ClipKind` per open layer: `Clip`, `Stacking`, `Reported`).
  `clip_since` — what a member is cut by — uses the semantic one; the
  output viewport and explicit clips are never replaced by the traversal
  bound.
- *The check* (`with_pass`, `note_join`, `viewports`). A culled pass
  predicts, from the steps simulated under the culled viewport with
  iced's own strict tests, the members that join, in order, and each
  one's translation. It is unsound — its membership discarded, the content
  traversed in full with primitives dropped (what it drew of its own plane
  stands: it drew what is in view), the layer untrusted until its content
  reports something new — when a member joins that was not predicted, out
  of order, at another translation, or with a clip of unknown provenance
  open between the layer and it (`TextureRenderer::raw_clips_since`), when
  a predicted member does not join, or when a reporting widget is handed a
  viewport other than the predicted one (something unreported narrowed or
  moved it). This catches hidden wrappers that clip or translate (a test
  wrapper forwarding its tree and `operate` and clipping with a plain
  layer falls back); **not caught**: a hidden wrapper whose effect is
  nothing under the culled viewport but something under the full one, or
  one that reorders children by viewport. That is the contract's limit,
  stated in `report`'s rustdoc.
- *Trust is opt-in (third review).* A review showed the uncaught case is
  real: a forwarding wrapper that clips only under a viewport taller than
  200 px changed 1 360 pixels against a full traversal while every counter
  stayed clean (`tests/findings.rs`, finding 1). Nothing in iced 0.14's
  erased interface can tell such a wrapper apart: its tag, state,
  children, diff, layout and `operate` are its content's, and its draw is
  observable only through what it hands on, which under the culled
  viewport is what the reports predicted. So a layer culls only when told
  its content is trusted: `Layer::culled_discovery(true)`, off by default,
  whose rustdoc states the promise (no hidden widget drawing differently
  under a larger viewport than skipping what lies outside it; everything
  painting within its layout box). Untold, a layer traverses in full,
  which is always sound. The same review found that an unsound pass's
  pixels stood (above: "what it drew of its own plane stands"); a live
  layer's culled pass is now captured and shown only if sound, otherwise
  discarded and drawn in full (finding 2). Report generations entered the
  walk as a wrapping sum, so (0, 1) → (1, 0) refreshed nothing; each now
  enters the ordered report hash (finding 3).
- *Where it applies.* The passes that find members: a live layer's
  capture (its list then covers the culled viewport: `Node::covered`), a
  reach, a tiled layer's membership pass, a root drawn live. A texture
  records its whole content anyway (it holds all of it). Never culled: a
  layer in or making a 3D context (a context orders and splits its planes
  as a whole), and a layer a pane of glass reads, or inside one (a blur
  reads past what is in view; `Frosted` marks its source in `layout`,
  before anything draws, `TextureCache::mark_glass_source`).
- *Refresh.* The walk runs every `RedrawRequested` (an `operate`: nothing
  drawn, no text, no canvas). When its result changes — layout, structure
  (members added, removed, moved), a scroll offset (a scrollable reports
  its translation), a report's `generation` (the explicit hook for custom
  widgets) — a layer whose members were last found culled finds them
  again. So does one whose selection grows (a member's footprint comes
  into view: its transform, or the view moving) or whose visible region
  leaves what its last capture covered (`discovery::still_covers`, checked
  where the visible region is noted, before the layer prepares). Nothing
  promises first-frame-only cost for custom widgets: every refresh is a
  culled pass, which can approach a full one.
- *Cost, measured* (`tests/culling.rs`, both backends). A 2 000 px list of
  40 rows (a box and a line of text each) in a live layer in a 100 px
  scrollable: the first frame draws 3 lines of text, against 40 in full;
  at rest none. Tiled, with canvases: the membership pass generates 3
  canvases instead of 40 (44 against 81 in the frame: the tiles in view
  are recorded whole, 1 024 texels). A member in row 4, 20 or 36 translated
  to the top: 5, 21 and 37 text draws against 40 — the way to a member far
  from where it shows holds every row between, and the cost approaches a
  full traversal's. A custom container through the trait: 3 against 40
  silent. Content a culled widget paints outside its layout box (a
  shadow) is culled with it, as iced's containers cull it.
- *Tests* (`tests/culling.rs`, pixels compared with the same scene drawn
  with culling off, `testing::cull_members(false)`, every frame, and work
  counted: `testing::DiscoveryCounts` — walks, culled and full passes,
  fallbacks, unknown contents, text draws — plus canvas generations and a
  probe's draws): an eligible path; a member off screen moved into view;
  transformed overflow under each unknown wrapper (stock `column`, `row`,
  `container`, `scrollable`, clipping `button`, `stack`, `keyed_column`,
  `tooltip`, `grid`: the unknown counter set, no culled pass; the hidden
  clipping wrapper: the fallback counter set) and under each of luminate's
  (culled, sound); a custom container opting in (and the same one silent:
  unknown); the wrapper's clip, translation and `forwards_unchanged`;
  layout, structure, scroll, outer scroll and `generation` changes; a
  member scrolled further into view inside a scrollable reaching past the
  culled viewport (`a_scrolled_member_keeps_its_full_clip`); buttons —
  a turned member overflowing a clipping button, one inside an ancestor
  clip, an off-screen button whose member moves into view, and an
  off-view button whose content is drawn into view; the pinned iced
  behaviour. The differential test starts on luminate's containers and
  toggles them with iced's (`own`), adds a clipping button around `B` or
  out of view with its member moved into view (`button`), and compares
  against a fresh build drawn with culling off.
- *Fail-first.* With the mechanism off (`enabled()` false) every culling
  test but the pinned one fails on its counters. With the semantic clip
  replaced by the culled one, `a_scrolled_member_keeps_its_full_clip`
  fails on pixels (frame 2 differs from a full traversal). With the check
  off, the hidden wrapper's fallback counter stays 0. With the refresh off,
  the `generation` case fails; the layout, structure, scroll and outer
  scroll cases pass anyway, because invalidations that existed before
  round P (a new member in the tree, a composite change, a strategy
  change) redo the pass there: those cases guard the result, not the
  mechanism. With the button's cut to the full viewport removed, the
  off-view button case fails on pixels. The scroll-clip and off-view
  button tests were written after the code and first passed vacuously
  (geometry that never narrowed a clip; content painted over by a later
  row); both were reworked until the disabled mechanism made them fail.
  Two model errors were found by the check (as fallbacks, never as wrong
  pixels) and fixed: luminate's `Stack` culls itself (its report said it
  did not), and the visible region was cut to a layer's own extent, which
  left out members shown past it. One was found by wrong pixels, which the
  check cannot see, once the existing tests ran on luminate's containers:
  `propagation.rs`'s edge-on member (`rotateY(90°)`) has a map invertible
  only in rounding, and its "visible region" came back as x from −8·10¹⁷
  to 0 — finite, and wrong. What is in view is now said only through an
  inverse that stretches no part of the region a million times
  (`discovery::usable_inverse`, the inverse's local Jacobian at the
  region's corners and centre: translations do not enter it), and only
  within 10⁷ units; otherwise it is unknown and the layer traverses in
  full. With it, that test passes; it failed before.

*Round P, review follow-up.*
- *Compatibility.* `iced_widget` is a direct dependency, default features
  off, none needed: luminate's containers take iced's `Catalog`, `Style`
  and `Status`, so luminate's `Theme` and any theme implementing iced's
  catalogs style them unchanged (`tests/compat.rs`,
  `a_custom_theme_styles_both`: a theme that is not iced's, implementing
  only iced's container, button and scrollable catalogs, draws iced's and
  luminate's widgets to the same pixels). The scrollable's own
  `Direction`, `Scrollbar`, `Anchor` and `Viewport` keep iced's cases,
  defaults and meaning; a `Scrollbar` is read through getters (`width()`)
  and built through `with_*` builders (`with_width(..)`, which clamp), its
  fields private — public fields could be mutated to values the builders
  rule out.
  `Anchor` converts to and from iced's losslessly; no conversion is offered
  from iced's `Scrollbar`, `Direction` or `Viewport`, whose settings cannot
  be read. `the_scrollable_behaves_as_iceds` drives iced's and luminate's
  scrollables with the same input — line and pixel wheel deltas on both
  axes, and iced's own `scroll_to`, `snap_to` and `scroll_by` operations
  addressed by the widget `Id` — over five configurations (each axis, an
  embedded scrollbar with margin and spacing, end anchoring, hidden bars)
  and requires the same pixels and the same reported viewports (absolute,
  reversed and relative offsets, bounds, content bounds) at every step.
- *Refresh, made exact.* The walk's result now also holds a hash of every
  report it received (each child's steps), so a scroll offset or a layout
  change of a reporting container is seen whether or not a member lies
  under it; and a change makes a layer find its members again whether its
  last pass was culled or full. Four tests change one thing at frame 3,
  where nothing older re-draws (the root layers ignore events), each
  against a fresh build drawn in full: `refresh_layout` (rows above a member
  grow), `refresh_scroll` (a scrollable inside a live layer jumps to its
  end), `refresh_outer_scroll` (the scrollable around a live layer
  scrolls), `refresh_coverage` (a moved root brings rows past what a live
  member captured into view). Disabling only the walk's refresh fails the
  first three; only the coverage check, the fourth; without the report
  hash, `refresh_scroll`; with the refresh limited to layers last drawn
  culled, `refresh_outer_scroll`. Found on the way: a live member is
  re-captured whenever its parent draws its content (it leaves live
  drawing, `leave_live`, and invalidates itself), which had masked the
  earlier refresh tests. No *structure* change was found that only the
  refresh catches: iced 0.14's keyed column diffs reordered children in
  place by index, so a swap reuses each layer's state for the other widget
  (a content change the application invalidates), and every other change
  of members recreates their state, which the older "new in the tree"
  mechanism handles.
- *Members dropped by a culled pass* release their textures (and their
  members'), freed once a frame passes unused (`node::release_dropped`).
  Found by the differential test (seeds 6 and 15 held a texture a fresh
  window does not). A member found earlier and now out of view, with no
  pass since, keeps its texture as a full traversal would; the
  differential's resource check is therefore no fewer textures than a
  fresh culled window holds and no more than a fresh window drawn in full.
- *A layer that never joins asks once.* A layer new in the tree asks the
  layer around to reach it; one its container culls (it lies past the
  layer around's box, or out of a culled viewport) never joins, and used to
  ask every frame — a reach every frame, which redraws a live member (a
  live member drawn in its parent's pass invalidates itself) and re-records
  it when its content cannot be kept. It now asks once per layer around
  (`Node::asked`, cleared when it joins); a change that could bring it in
  — a layout change, an invalidation, a refresh — redraws the layer around
  anyway. Predates round P; found by the long differential run with `D`
  (seed 20: `A` recorded every frame at rest) and pinned by
  `an_unreached_member_asks_once` (passes at rest: 1 a frame before, 0
  after).
- *Resources of a removed member* (`tests/culling.rs`,
  `a_removed_member_lets_its_texture_go`). The cleanup contract, stated on
  `TextureCache`: a layer removed from the tree drops its handles (its
  state's, and the scene node's once the layer around finds its members
  again, that frame); its texture goes at the first frame boundary (a
  present, a headless screenshot, or one refused because the frame was
  drawn for another scale — every frame ends exactly once) after the last
  handle, an application's
  included, is dropped. A texture whose handles live but that no way of
  drawing uses any more is freed at the boundary after a whole frame in
  which nothing used it. The test records a member under an explicit
  handle, removes it in a frame whose refresh is culled (asserted), drops
  the handle, draws one more frame and asserts, by the cache's identity
  (`testing::holds_texture`), that the store no longer holds its texture.
  It fails with the store's reclamation disabled (`trim` keeping dead
  entries) and with membership removal disabled — both routes, the state's
  drop leaving its parent and a culled pass dropping a member it did not
  find (either alone passes: the other removes it). The control,
  `a_member_out_of_view_stays_valid`, moves the member 1 500 px out of view
  and back: it stays the same member, drawn as a fresh build draws it, and
  keeps its texture (measured: held while out of view).
- *Differential coverage.* A layer `D` (a 2 000 px list of 40 rows in a 70
  px scrollable, holding a member) in four modes — none, a live member of
  the root, a tiled member of the root, a live layer of its own culled every
  frame — with its anchor flipped, its member moved between rows and into
  view, and turned; the scene starts with it live. The counters are taken
  over the retained windows only (the references never cull), and split:
  texture records (a layer's texture holds all of its content: never
  culled), and full passes of layers wholly in view (nothing to save).
  `pane_grid` falls back as unknown (`unknown_wrappers_fall_back`). Counted
  over the retained windows, each backend alike (the counts are the same
  on both): seeds 1–128, 24 frames — frames with `D`: 1 198 culled passes,
  4 497 full (2 315 of unknown content, 1 666 of layers wholly in view),
  3 665 texture records, no fallback; without `D`: 7 culled, 463 full.
  Long mode, seeds 1–32, 200 frames — with `D`: 1 383 culled, 9 958 full
  (5 327 unknown, 2 240 wholly in view), 5 197 texture records, no
  fallback; without `D`: 5 culled, 2 627 full. The full passes left besides
  those are layers that are never culled (in or making a 3D context, read
  by glass) and passes after a change that left nothing to keep.

Found on the way: the uniform stride of batched composites (fixed in
round F), and a pager outside the viewport drawing in its whole box.

*Differential test* (`tests/differential.rs`): a retained window against a
fresh build of the same state, rendered once, byte for byte, both
backends, over random mutations (strategy switches, whole and region
invalidations — some from another thread — content-stack pages, morphs,
explicit and turned clips, overflow, group opacity, preserve-3d, glass
panes, members added and removed). It found, and the fixes cover:
members added or removed without a traversal (a layer new in the tree now
asks the layer around to reach it; one leaving removes itself);
`keep_content` consuming an invalidation for content it could not keep
(a canvas); strategy transitions keeping state from the previous strategy
(Live, Texture and Tiled now start over); tiles of an earlier tiling
surviving a restart (their area stamps could collide); glass registrations
missing for planes of a context; a layer drawing through its surface only
when glass read it. Seeds 1 and 5 failed before those fixes. The
thirteen seeds that then still differed are fixed, by cause:
- *Glass registered from inside a recording* (seeds 8, 19, 25): a layer
  noted for glass while a group surface or a texture was being recorded
  gave its map to that texture's pixels, which glass took for device
  pixels. A registration now carries the recording it was made in
  (`TextureRenderer::recording`), and glass maps it through where that
  texture is placed this frame (`placement_of`, `resolve`).
- *Planes of a context noting no placement* (15, 17, 21, 22, and 25
  again): `draw_context` noted none, so a 2D placement of an earlier
  frame stood and glass read a stale frame; `collect` notes each plane's
  placement and flattened mapping.
- *A tiled layer's plan after a resize* (2, 3, 4, 11, 13, 20): the plan
  kept tile rectangles from the size it was made at (a tile recorded at
  the small layout, 132 × 62, after the layer grew); the wanted tiles are
  re-read at the current extent (`tile_of`).
A wider sweep (seeds 33 to 128, 24 frames) then found 84 and 98: a tiled
group's surface tiles survived a tiling restart, and new tiles starting at
generation 1 could stamp-collide with them; a restart clears them. `A` may
now also be a group of its own (`a_group`), so its overflow tiles. All 32
seeds pass on both backends (the default run, 24 frames each), as do 200
frames each (`DIFFERENTIAL_LONG=1`) and seeds 33 to 128
(`DIFFERENTIAL_SEEDS=33..128`).

## 3D rendering contexts (M4)

- `Layer::perspective(d)` (∞ = none, `< 1px` clamps) about
  `perspective_origin` gives `T(o)·perspective(d)·T(−o)`, applied to the
  members' placements: the scene draws a member under `carried · P ·
  relative` (`node::render_members`), so a flat member is foreshortened by
  its parent's perspective, as in CSS, and a context member through the
  accumulated matrix.
- `transform_style(Preserve3d)` with no grouping property (opacity < 1,
  corners, live warp, morph — CSS §7.1), no backdrop filter but `none`
  (D16) and no `filter` but `none`, identities included (D18; both in
  `docs/design/filter.md`) makes the layer extend a context;
  the outermost such layer establishes it. Its planes are collected from
  the retained nodes, with no traversal of the widget tree
  (`node::render_context`, `collect`): each participant's plane under the
  accumulated `M · P` of the layers between, its attachment translations
  included; a preserving member recurses, a flat one adds its surface
  (own plane plus members flattened into it).
- **A flat layer flattens its members (D29).** CSS flattens what a
  `transform-style: flat` layer holds into its plane before its own
  transform carries it. So a member's depth moves nothing once the layer is
  turned in 3D. The map a non-preserving layer gives its members
  (`Picture::children`, in `cached.rs`) goes through `node::flattening`:
  `map · Z`, with `Z = Matrix3d::IDENTITY.flattened()`, so composed with a
  member's map `B` it is `map · B.flattened()`.
  - It is exact: the input-depth column is set to zero, nothing is
    computed. A map whose rows x, y and w ignore depth (every 2D map) is
    returned as it is.
  - Every consumer of the children map inherits it: members drawn, the
    prefix and a backdrop's source, footprints, damage, hit testing and
    glass placement.
  - Before, `translateZ(40px)` under `perspective(200px) rotateY(50deg)`
    moved a member about 31 px out of the plane, where a `Stack`'s layer
    clip cut it away whole.
  - Row z is kept (`map · Z`, not a reset row): an outer perspective still
    reads the flat plane's own depth (`propagation`
    `a_region_reaches_every_ancestor` was red with row z reset).
- **A context root in a flat parent orders, then flattens (D29).** A
  context is ordered in its own space and then flattened into its flat
  parent's plane. A turned flat parent leaves row z without the planes'
  depth, which would order them all as coplanar. So `render` gives a
  context root whose parent is flat `node::own_depth`: row z of its map set
  to (0, 0, 1, 0). Rows x, y and w, which decide what is drawn, are
  untouched. Points of one view ray still order as their depths in the
  context do, since row z is taken after the parent's perspective. A
  context root drawn through a preserving parent path (`render_prefix`)
  keeps the outer depth, deliberately.
  - Tests (`transform3d`, CPU and `gpu::`):
    `a_flat_parent_flattens_its_members_depth` (three turns, depths ±40,
    luminate's `stack`) and
    `a_context_in_a_flat_parent_is_ordered_then_flattened`. Both were red
    without the flattening; the second also without `own_depth`, on CPU,
    AMD and llvmpipe.
- `TextureRenderer::draw_context(planes, clip)` orders the planes with
  `scene::order` at the device scale (so only drawing planes enter the BSP,
  and split pieces are kept, however thin) and rasterises the pieces in
  device pixels: four samples per pixel at the standard 4× positions,
  coverage by an exactly antisymmetric edge function with the top-left
  rule (`context::covers`; a property test splits squares through sample
  positions and checks every sample has exactly one owner), shading once
  per pixel at its centre through the plane's inverse (bilinear, opacity,
  analytic rounded corners), source-over per sample in order, resolved by
  averaging. tiny-skia: `context::rasterise`. wgpu (`context_gpu.rs`,
  `shader/context.wgsl`): the pieces as triangle fans into a 4×
  multisampled offscreen target, one uniform block per plane, resolved, then
  composited 1:1 in a second pass; the rasteriser supplies the samples and
  the tie rule.
- Hit testing: the root keeps the planes it last drew (with the device
  scale) in its node, finds the piece under the pointer
  (`node::context_hit`, the same order and pieces as drawn), and publishes
  the hit through `Frame::Updating` around its content's `update` and
  `mouse_interaction`; a participant's content gets the local point when
  its plane is hit and `Unavailable` otherwise. Flat nesting keeps iced's
  no-occlusion mapping.
- Clips between participants cut their pieces (fragment ∩ clip polygon)
  before coverage, and hit testing uses the same pieces; morphs are part
  of a participant's placement (its crop a clip); a warped participant
  shows its warp through its surface; a tiled participant contributes one
  coplanar plane per visible tile, cut to the part it owns, its corners
  rounded on the whole layer's box (a flat one with members, or warped,
  one per tile of its surface). Corners use `geometry::corner_coverage`
  (rounded over straight analytic coverage, inside corner squares only,
  along the edge normal) so straight edges are covered once, by samples;
  each plane is reconstructed with its layer's filter, as a composite is.
- Limits: the software raster is not cached between frames; a warped
  participant is cut to its padded box.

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

`texture_cache/tests/sharpness_ab.rs` (wgpu, diagnostic): a second
fractional axis must cost a Catmull-Rom composite at least 15% more ink
spread than one. The ratio it measures is 2.23 / 1.72 = 1.297 on NVIDIA
RTX 3050, Intel Iris Xe and llvmpipe alike, and the same at every commit
back to the one that added the test (`b08fe6b`, checked there and at
`b23b531`, `97e1bc8`, `77a4ae2`, `2b25b50`, `f158515`): no regression,
and nothing adapter-specific; the 1.3 it first asked for was never met
here. A free second axis would give 1; the bound is halfway.

`texture_cache/tests/extremes.rs`: layers from 2·10⁴ to 3·10³⁸ long on
both backends, every view the picture it should be within a bounded
work per frame, and a checkerboard twelve million pixels along exact (see
*Extreme extents*). `texture_cache/tests/tiles.rs`: a text editor and a canvas 17 000 px long
(past both backends' limits), as a root, a member of a turned layer, a
plane of a preserve-3d context and a member under group opacity, each equal
to the same widget at a size one texture holds; far into each, across a
tile boundary, every tile drawn at its own translation; scrolling a
200 000 px canvas keeps at most 12 textures. `tests/seams.rs` forces tiles
(every texture past one tile counts as too large) and compares with one
texture: a one-pixel checkerboard across a tile corner at a fractional
offset, turned, under Catmull-Rom, translucent, as a member; a genie and a
morph of the whole tiled layer (the morph against the layer recorded at
the coarser level it takes); a tiled group with a member over its content,
flat and in a context — all exactly equal. `tests/lod.rs`: a genie over a
layer of 81 full-resolution tiles shows all of it within the budget (levels
0 and 1); a far group under perspective, its visible part past one
texture, equals the group recorded at an eighth of the resolution, exactly
(level 3); levels meeting under steep perspective leave no seam; a scroll
records only the surface tiles that come into view; memory stays within
the budget; an image in a coarse level and a member with one-pixel detail
in a coarse surface tile are linear half grey, area-filtered; a tiled
group follows its perspective; a member tile re-records only the surface
tiles it lands in; glass reads a layer too large for one texture; an image
shows on its first frame; a region invalidated redraws one area, an
invalidation redraws every area in use but reduces only the changed one,
a far region shown again draws nothing — each equal to a from-scratch
build. `tests/glass_tiles.rs`: a pane larger than one texture over a tiled
layer, from its first frame, within 1/255 of the same over one texture, no
seam between its parts. `tests/glass_cache.rs`: glass inputs kept and
re-blurred only where what they read changed. `tests/propagation.rs`:
regions through three ancestors' maps, and the fallback to everything.
`hash::tests` and `hash_gpu::tests`: the area hash, byte for byte on both
backends. `tests/footprint.rs`: changed pixels within the region under
minification, fractional placement across a tile boundary and meeting
levels. `tests/members.rs`: each member accounted for on its own, and
overflow visible. `tests/sampling.rs` holds the fast-read
contract; `reduce_gpu::tests` the byte-for-byte halving. All run on both
backends (the GPU ones locally).

Unit tests in each module (§16 matrices, perspective, inverse and singular
cases, flattening, backface rules including off-axis perspective, the §4.2
cut and its 3/4/5-vertex polygons, Jacobian against finite differences, the
affine bound against dense sampling, decomposition round trips over 206
seeded matrices, slerp ends, robustness and arcs, §14 pairing, transform
transitions with deferred snapshots, lanes, scene order against hit test,
extreme values).
