# Changelog

All notable changes to the four crates of this workspace are documented here.
The crates are released together with the same version. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[Semantic Versioning](https://semver.org/). Before 1.0, minor versions may
break the API; every break is listed under **Changed** or **Removed**.

## [Unreleased]

The first release. What each crate provides:

> **Note on commit `b10b809`** ("retained compositing scene, preserve-3d and
> culled discovery"): its message says `TextureRenderer` gained "record and
> reduce variants". `record` already existed. What it actually added:
> the required methods `with_primitives`, `note_flattened`,
> `transformation`, `clip_depth`, `clip_since`, `draw_context`, `reduce`,
> `hash_area`, `note_window`, `recording`, `placement_of`, `note_placed`,
> `fits`, `capture` and `replay`, and the provided methods
> `with_stacking_layer`, `with_reported_layer`, `raw_clips_since`,
> `set_evictable` and `frame`.

### Fixed (item 4 publication)

- An unscoped `Publisher::window` can read from a window registered by
  `iced_luminate::daemon`. Within a publication scope, scoped and unscoped
  handles for the same window share one claim and one source identity.
- Concurrent publication-domain lookup and teardown release the directory
  lock before filtering domains, avoiding a stall when a domain closes.

### Fixed (item 4 Reader bounds)

- Exact footprint bounds clamp each rounded coordinate toward its own sign.
  The GPU renderer can discard eligible picture-free named groups when exact
  convex geometry proves that their Reader and output have zero coverage.
- Glass runs check the total Reader cost before building tile grids, check
  exclusion-plan costs before admitting each node, and validate GPU snapshot
  targets before rasterizing them. Admitted Readers retain their full filter
  reach and exact partial tile coverage.
- The GPU snapshot renderer builds AREA sampling stencils one replay window
  at a time and preserves both the sampled colors and their classification.
- Deferred glass retains the immutable AREA classification texture when it
  freezes a named source, preserving the original point-versus-area sampling
  decisions during replay.
- Standalone named GPU glass with fractional opacity retains its group
  compositing step so the filtered backdrop applies the authored opacity.
- The GPU coverage planner omits cut records for exact pixel-aligned
  rectangles without rounded edges. It allocates tile order matrices only
  where depth can change painting order.

### Changed (item 4: per-window animated layout grid)

- `iced_animate::widget::Sized` now requires its `Renderer` to implement the
  new `iced_animate::DeviceGrid` trait. `iced_texture_cache` renderers report
  the scale adopted by their own window, so animated size, padding and
  collapse snap independently in windows at different scales instead of to
  the last process-wide scale that happened to be published. Stock iced
  renderers implement the trait with `None` and keep the existing
  `set_scale_factor` fallback. On an initial or changed window scale that iced
  reveals only at present, the existing frame-target mismatch rejects that
  old-scale frame and the immediate redraw lays out on the newly adopted
  renderer grid.

### Added (item 4: filter effects)

- `iced_animate::filter`: CSS filter functions (`Filter`, `FilterList`,
  `DropShadow`) as backend-free arithmetic — Filter Effects 1's matrices,
  exact fusion, one Gaussian kernel computed in `f64` for both backends
  (reduced grids with a measured worst-case bound, any σ), extents and
  damage regions, and a `Plan` with its `error_bound()`; `Plan::run`, the
  `f32` executor. Animation: `Motion::filter` (and `Motion::to`), function by
  function per §14.1, discrete where lists do not correspond.
- `Layer::filter`: CSS `filter` on a layer and its members, on both
  backends (the wgpu shader mirrors the executor step for step), its
  corners cut before the filter, opacity after; minified through reduced
  levels; damage and footprints grown by the filter's extent.
- Past one texture (in tiles, a group past one surface, an extent past the
  device limit) a filtered picture is filtered in bounded output parts.
  Each part reads the intersection of the filter's reach with the finite
  source, through bounded resident windows when that input is itself past
  the limit; the parts share one logical lattice, reduction anchors and
  half-open ownership, so they give the picture one texture gives. This is
  also the path for a composition run's backdrop input and post-glass CSS
  output. Ordinary oversized content is not silently drawn unfiltered.
- `Layer::backdrop_filter` and `Layer::backdrop`: CSS `backdrop-filter`.
  `effect::Backdrop::root()` (the default) reads what is painted before the
  layer from its nearest backdrop root, in paint order, through the layer's
  projection into its own grid; `effect::BackdropEdge::Mirror` (the
  default, CSS) or `Surrounding`; `Backdrop::of(source)` reads a named
  source as `frosted` does. Cut by the layer's corners, under its content,
  its opacity over both; minified, reduced before it is composited.
- A filtered layer in a 3D rendering context is a plane of it still,
  filtered before projection, hit as its box (its shadow is not hit).
- Glass over a filtered layer reads its filtered picture — drawn whole, in
  tiles, minified, inside a group or as a plane of a context — the same
  from the first frame on.
- Backdrop filters on planes of a 3D rendering context: each piece the
  context's order cuts a plane into reads what is painted before that
  piece. `ContextPlane::piece`: a context drawn as pieces already ordered.
- `Frosted::filter` and `Frost::filter`: a filter chain after the glass's
  blur.
- `iced_texture_cache::effect` (`FilterJob`, `CornerMask`, `Backdrop`,
  `BackdropEdge`); `testing::texture_bytes` and
  `testing::last_backdrop_reduction`.
- `docs/design/filter.md`; the overview example's Filters page.
- Filter arithmetic (D1): every weighted sum is a balanced pairwise tree,
  the same on both backends (`iced_animate::filter::Pairwise`,
  `shader/pairwise.wgsl`), and the shader keeps its arithmetic from the
  compiler (guarded products and sums, an exactly rounded unpremultiplying
  division), so the wgpu passes equal `Plan::run` bit for bit before the
  store on every adapter tested. `Plan::error_bound` is propagated forward
  through the passes (∞-norm) with every rounding counted; the new
  `Plan::meets_budget` says whether the plan keeps the half-step guarantee
  (`blur(13px) brightness(30)`: bound 0.873 → 0.447 steps, now within it).
  `testing::gpu_filter_f32` and `testing::group_surface_records`.

### Tests (item 4, takeover 11: D6 and D8 evidence)

- `tests/named_group.rs`: a named backdrop on a group under rotated and
  skewed clips, against an independent `f64` reference.
- `tests/feedback_lifetime.rs`: feedback with the source in tiles, a
  resized pane and window, readers and cycle sources removed, each frame
  against a one-step reference and settling on the never-stopping one.
  A scale change during feedback is a known issue (its test is ignored).

### Fixed (item 4, takeover 12: D8)

- Feedback across a scale change: the frame after it read the source's
  picture at the wrong size (at 1 → 2, a quarter of the pane carried the
  picture and the rest read nothing). The boundary's capture drew the
  frame's new pictures over the frame before's textures; it now draws the
  source as the frame before left it. `feedback_through_scale_changes`
  runs (no longer ignored), with a tiled source rescaled and the source
  resized added.

### Changed (item 4, takeover 12: D17)

- The gradient shader's period and turn decisions (`⌊x/L⌋`) divide
  through the exactly rounded `divide` (now `shader/divide.wgsl`, shared
  with the filter shader) instead of WGSL's `/`, which on AMD RADV is up
  to 2 ulp off and took the period before. Rendered output is unchanged
  on every adapter tested. Cost on AMD: up to +15 % frame time for a
  full-window repeating conic, +10 % for a conic, at most +5 % for
  repeating lines and circles (`tests/gradient_timing.rs`, an on-demand
  measurement).

### Changed (item 4: D20 source-owned Frosted reads)

- **Visible:** `frosted(source)` now reads the same immutable, source-owned
  frame-boundary snapshot as `Backdrop::of(source)`. Draw order no longer
  selects this frame's mutable texture versus the previous one. Before the
  source has completed a publishable frame the pane is transparent, with no
  live fallback; a changed source version is adopted at the next boundary.

### Changed (item 4: D4 bounded filter and glass storage)

- Oversized backdrop inputs, filtered pictures and post-glass CSS outputs
  are represented as windows of one logical store, not as a hidden whole
  texture or a primary/compatibility part. Input clips apply before the
  filter, output clips after it, the filter's phase and reduction anchors
  stay global, and one group opacity applies after the parts are joined.
  The software executor keeps a bounded resident set of immutable input
  windows; the GPU path preserves the same native stored bytes and converts
  to the filter working representation only at the filter boundary.
- A custom `TextureRenderer` used for filters must be able to hold the
  smallest exact output window: one owned texel and the two-texel
  reconstruction gutter on each side (5 texels per side). The built-in
  limits are 8,192 on wgpu and 16,384 on tiny-skia. A smaller diagnostic
  limit is an unsupported test configuration, not ordinary oversized-source
  behaviour; luminate reports it explicitly instead of drawing an
  unfiltered or transparent substitute.
- Source snapshots keep one immutable native level-zero grid even when its
  storage is multipart. A held old publication may build a previously-unused
  mip only after successors crossed later boundaries and rerecorded source
  spares; its old level zero and lazy mip still use the old bytes. Clean
  successor tiles may be reused without mutating that owner.
- Feedback whose source and pane both exceed the effective texture limit uses
  the same source-owned snapshot recurrence as a fitting scene. Its native
  snapshot allocations and pane surfaces remain bounded; changing only the
  physical partition leaves every frame and fixed-point decision unchanged.

### Fixed (the software backend's quad shadows and text damage)

- On `tiny-skia`, a quad's shadow (the primary button's glow, and every
  themed shadow) was left behind where it had been, painted twice (a seam
  and a darker glow where a damage rectangle met the quad), erased where a
  damage rectangle met only the shadow, and drawn past its layer's clip;
  and a label could vanish after a scroll (text damage mapped with another
  item's transformation). All are stock `iced_tiny_skia` 0.14.1 behaviour
  (`Layer::damage`, `Engine::draw_quad`); stock iced stays as it is.
  - The software half holds a frame until it ends (`tape`) and hands it to
    `iced_tiny_skia` in iced's own order, every visible quad shadow cut out
    of its quad and drawn as an image of exactly the pixels iced paints, one
    texel per device pixel through an identity transform (padded with
    transparent texels where no `f32` bounds give one), in a layer of its
    own between the quads before and after it, with its layer's clip.
  - `TinySkiaCompositor` presents through its own surface (`TinySkiaSurface`,
    `softbuffer` 0.4, as iced's) and present (`soft_present`): iced's, with
    text pairs whose transformations or clips differ damaged whole.
  - Whole frames are byte-identical to stock `iced_tiny_skia`'s wherever
    stock is right (draw order included, at scales 0.75 to 3), and frames
    presented over the last one equal the same frames drawn whole
    (`tests/tiny_skia_shadow_damage.rs`); the defect scenes equal a patched
    `iced_tiny_skia` (scratch oracle) at scales 1, 1.25, 1.5 and 2. wgpu is
    unchanged.
  - `testing::SoftwarePresent` and `testing::stock_software_frames` (also
    `LUMINATE_STOCK_SOFTWARE=1`): the software present short of a window,
    and the mechanism switched off for comparison. `iced_tiny_skia`'s
    `geometry` feature is now always on with `tiny-skia` (an editor's text
    is handed over as a one-item geometry text group).
  - Breaking: `TinySkiaCompositor`'s surface is `TinySkiaSurface`.
  - Cost (overview, measured): the hand-over adds a median 2 to 7 µs a
    frame; the present's time is within run-to-run spread (see
    `docs/known-issues.md`).

### Fixed (the gradient shader's compile: the gradients page froze)

- The first gradient drawn on Mesa ANV froze the UI thread for 66 s and
  took 3 GB while the driver compiled `gradient.wgsl` (36 s and 1.9 GB
  before the exact `divide`). Two changes, both output-neutral:
  - `divide` (`shader/divide.wgsl`, shared by the gradient, filter and
    composite shaders) is loop-free: WGSL's `/` estimates the significands'
    quotient and an exact integer remainder corrects it. Bit for bit the
    24-step long division it replaces on every input (proof in
    `docs/design/gradient.md`, "The exact division"; `tests/divide.rs`,
    CPU and GPU, the long division kept as the reference in
    `tests/data/divide_long.wgsl`).
  - The gradient pipeline is specialised: one render pipeline per
    variant — the field kinds (radial, conic, zero-width), period,
    snapshot and colour spaces a draw's terms use — built from
    `gradient.wgsl` with the other blocks left out (`//#if` directives).
    With every feature on the text is the old shader, token for token
    (asserted). Every variant draws the bytes the old shader draws
    (`tests/gradient_variants.rs`, Intel ANV and llvmpipe).
  - A size regression test: each variant's naga SPIR-V instruction count
    after inlining is held to a recorded budget
    (`texture_cache/src/gradient/shader_budgets.txt`).
- A window's renderer builds gradient pipelines in the background and
  draws the gradient from the CPU's raster until its pipeline is ready;
  the build then wakes the application and every window draws again.
  `iced_texture_cache::wake_on_pipelines` (a task: `RedrawAll` after each
  build) and `iced_texture_cache::pipeline_wakes` (a subscription) are
  new; `iced_luminate::application` and `daemon` start the task
  themselves. An application started otherwise batches the task with its
  boot task (or maps the subscription to a message it ignores); without
  either, a raster stays until the window draws again. Headless renderers
  build at once. The replacement is a one-time step where the CPU's
  raster and the shader differ: measured, at most 4 levels undithered
  (one outlier of 13 on Intel ANV), 13 levels dithered at a few pixels
  (`docs/known-issues.md`). When a pipeline lands, a paint whose raster
  is still at hand keeps it while its CPU share is computed on a thread
  of its own (the share then wakes the windows too), and a raster's tiles
  are computed on threads of their own between the draw's `prepare` and
  `render`: same images, fewer long frames (llvmpipe, the overview's
  Gradients page: first frames 199 → 142–147 ms, the frames pipelines
  land in no longer compute shares).
- Testing hooks: `testing::override_gradient_shader`,
  `testing::gradient_shader_whole`, `testing::gradient_variants_drawn`,
  `testing::build_gradient_pipelines_in_background`,
  `testing::gradient_background_builds`.
- **Breaking:** `GradientRenderer` gains the required
  `gradient_encoding()`: gradients are resolved for the drawing backend's
  storage, `Encoding::Linear` on `wgpu` and `Encoding::Srgb` on
  tiny-skia (D62). Since `web-colors` was removed (D60) every backend
  resolved for linear storage, and tiny-skia, which stores sRGB-encoded
  bytes, drew gradients up to 74 levels off
  (`gradient_evidence` `the_software_backend_meets_the_targets`).

### Fixed (item 4, takeover 36: D68, gradients dithered and quantised in the stored encoding)

- On `wgpu` a gradient's colour was rounded to `1/255` of LINEAR light and
  the `Rgba8UnormSrgb` target then encoded it: near black one step was up
  to 13 stored levels (pixels 7 levels high undithered, 18 dithered, against
  the `f64` reference on Intel). The shader and the CPU raster (the fallback
  and the raster drawn while a pipeline builds) now dither and round the
  ENCODED level once, cap it by the alpha in linear light, and write the
  level's exact decoded value, which the target stores back unchanged.
  tiny-skia is unchanged. Specified in `docs/design/gradient.md`,
  "Dithering and quantisation" (what one level is, the noise sequence and
  its zero mean, alpha, endpoints, where the one rounding happens); an
  exact half now rounds away from zero in the shader too.
- **Breaking:** `iced_animate::gradient::paint::quantise` takes a
  `paint::Storage`; new `paint::srgb_decoded()` and `paint::srgb_cap()`.
- New `texture_cache/tests/gradient_storage.rs` (every level and every
  alpha level, near-black and translucent ramps against
  `gradient_reference`, partitions, the CPU-to-GPU handoff).
  `gradients.rs`' 16 GPU parity tests hold the shader to the CPU raster in
  wgpu's own storage (D62); `both_backends_agree` is renamed
  `the_shader_draws_as_the_cpu_raster`.
- Every gradient shader variant grows by 237 instructions
  (`shader_budgets.txt`).
- The one-time step when a pipeline built in the background replaces the
  CPU's raster is now at most 1 level (re-measured on Intel ANV and
  llvmpipe; it was up to 13).
- Still open: wgpu's 8-bit LINEAR alpha near opaque over light content
  (D73, `docs/known-issues.md`).

### Changed (item 4, takeover 37: D73, the gradient reference as stored; tests only)

- `gradient_reference` (test-only crate) gains `storage` (the declared
  8-bit storage boundary, D68's rules typed independently of `paint.rs`,
  for encoded and `Rgba8UnormSrgb` targets), `exact` (pixels with
  analytic rounded-rectangle coverage, adaptive Gauss–Kronrod split at the
  shape's and the stops' curves) and `mix` (cross-fades as declared).
- `gradient_evidence` holds STORED levels to the reference as stored and
  checks the displayed bytes are that store composited; the format's own
  cost is reported apart. New: the reference's convergence, cross-fades
  against the reference, alpha under half a level (`gradient_storage`).
  Open on wgpu: D89 (`docs/known-issues.md`).

### Fixed (item 4, takeover 38 and build round GRADIENT: D89, the exact footprint, and the release blocker)

- D89: a pixel's colour is integrated over the area it covers, split where
  the colour jumps: a conic pixel over a jump (a hard stop, a repeated
  stop, the seam) or near its centre by its area in each angle
  (`conic_sweep`); a radial pixel over a jump by its area at each radius
  (`radial_disk`, previously only near the centre or where the circles
  bow across it); a pixel the shape's corner covers in part in sub-pixels
  cut to the straight edges, weighted by their exact covered area and
  refined until the stored byte is decided (`Device::shade_local`). The
  pixel beside a ray of the repeating conic checker no longer takes 0.12 %
  of the other wedge's colour.
- wgpu: the shader runs only the wholly covered fast path; every other
  pixel is computed on the CPU by the CPU raster's own function and drawn
  from its stored bytes (`gradient/edges.rs`, kept while the paint is
  drawn unchanged). Compile (Mesa's cache off, the pipeline alone): every
  measured variant 0.66–0.99 s on Intel ANV, 0.16–0.76 s on llvmpipe
  (D89 in the shader: `conic/srgb_curve` 50.7 s, `conic+period/hwb`
  71.8 s on Intel; round 36: 2.6–14.2 s); a small
  `conic+period/hwb` paint's frame 449 → 16–20 ms; eight full-frame
  gradients 27.5 → 10.3–11.5 ms of GPU time on Intel, 0.9–1.3 s → 146 ms
  on llvmpipe (the shader's tables are uniforms: as WGSL `const` arrays
  read at a runtime index, llvmpipe built them on the stack per pixel).
- A conic seam pixel's area just below 0° took the line's start colour
  instead of its end's (up to 7 levels, `gradient_evidence`'s "conic from
  20deg"): fixed. `gradient_evidence` now meets every target on tiny-skia
  and wgpu (every class within 1 level on Intel).
- Tests: `gradient_reference::snapshot` (binary16 texels, as declared);
  `gradient_evidence` holds snapshots, alone and cross-faded with a live
  gradient, and gradient boxes 1e9 and 1e12 px away to the reference as
  stored, on both backends.
- Testing hooks: `testing::gradient_edge_work`,
  `testing::gradient_pipeline_builds`.

### Changed (item 4, takeover 36: D65, one exact sampler on wgpu) — breaking for tests
- wgpu: every composite now reads its texture texel by texel through the
  one exact sampler (`composite.wgsl` `reconstruct_at`, at the read
  object's position), a texture that is all of its layer and glass over a
  whole blurred derivative included. The hardware-filtered fast path is
  gone: its weights are quantised (1/256 a texel), and with D60's sRGB
  textures the error near black was amplified by the encode's slope (up to
  4 levels on Intel). A layer in one texture now reads as the same layer in
  tiles byte for byte, and every read is a store of the `f64` model of the
  sampler (`tests/sampling.rs`). Removed: the 2/255 fast-path contract.
- `testing::exact_sampling` is removed (takeover 37): every read is exact,
  so it had nothing left to switch.
- Tests (takeover 38, D62): `clips`, `corner_coverage`, `extremes`,
  `layers` and `backdrop_3d` hold each backend exactly to an independent
  reference in its own blending space instead of comparing the backends or
  encoded-space values; `layers`' `clip_coverage_agrees_on_both_backends`
  is now `the_clip_covers_as_its_rule_says`, `corner_coverage`'s GPU test
  `the_gpu_renderer_matches_the_f64_reference_as_stored`.
- Cost: measured in `docs/known-issues.md` "D65 cost" (wall clock).

### Added (item 4, build round D71-CORE: exact per-plane coverage core, D71/D77–D111)

- New tests-only workspace crate `coverage_reference`: an independent EXACT
  reference (rational arithmetic) for pixel coverage, per-point visibility,
  D110 coplanarity, composition runs with one quantisation per store, D99's
  table (version 1, derived exactly) and D85 validity.
- `iced_texture_cache` (internal): the `coverage` core.
  - Exact device geometry from the declared inputs.
  - Certified area of regions bounded by lines and conic corner arcs: exact
    root isolation, and closed-form arcs refined until the byte is decided.
  - The per-pixel visibility partition and hit test.
  - A CPU composition-run evaluator.
  - D99's committed quantiser table, `TABLE_VERSION = 1`.
  - Multi-arc pixels that cannot be decided return an explicit error
    (D111's route R2 is not implemented), never a silent rounding.
- Dependencies: `iced_texture_cache` now depends on `num-bigint`,
  `num-rational`, `num-traits` and `num-integer`.
- The software composite can take EXACT area coverage for plain quads behind
  `testing::exact_coverage(true)`. It is off by default until the GPU path
  and the contract tests' references follow. When on, partly covered edge
  pixels change: for example, a turned opaque quad's edge alpha bytes are
  the exact area, rounded once, instead of the centre ramp.

### Changed (item 4, build round D71-3D: 3D contexts by per-pixel visibility, D78/D80/D83/D96/D110)

- 3D contexts, both backends: each pixel is partitioned by visibility —
  every plane's exact footprint (box, rounded shape, clip, near cut) and,
  where planes cross, their intersection line by per-point depth — and the
  regions' back-to-front `over` is weighted by area and quantised ONCE.
  Changed bytes: plane edges, rounded corners and intersection lines are
  area coverage instead of 4× multisample quarters; a translucent stack in
  a context is rounded once instead of after every plane (≤ 2 levels);
  thin planes are no longer dropped below 1/64 px (they cover their area).
- Ordering is per point by post-projective depth from each plane's
  supporting plane (D110): planes built in one plane construction (in-plane
  steps under one ancestor: 2D placements, perspective) tie exactly and go
  by painting order; others are compared exactly as geometry, without the
  BSP's 16-ulp margin. Hit testing uses the same footprints and depth.
- Shading (D83/D96): one sample per plane per pixel, at the centre through
  the plane's own map; outside its picture the sample is clamped to its
  edge (plane-edge extension), so `Snap` edges show the edge texel instead
  of transparency. The corner ramp factor is gone (corners are coverage).
- wgpu: the MSAA target, its ping-pong, per-sample shading and resolve are
  removed. A context is two stages: each plane's sample stored exactly in
  an atlas (one texture bound per draw, no plane-count limit), then one
  pass valuing every pixel from a CPU tile plan; past the atlas budget it
  is drawn in bands of rows, byte-identical. Adapters without per-sample
  shading (some GL ones) are accepted again.
- Cost, 9 full-frame planes at 1024×768 (`perf` `context9`): Intel 62 →
  21.5 ms wall per frame (GPU 40.5 → 10.9 ms); llvmpipe 151 ms wall.
- Interim (assumptions.md "Build round D71-3D"): the context's arithmetic
  is `f64` (CPU) and `f32` (GPU), not D71-CORE's certified enclosures, and
  corner arcs are chords within 1/4096 px; a context is one run of its own
  until D71-CORE's run assembly makes it a block in the enclosing run.
- Tests: `context_rounding` now holds both backends to the one-rounding
  area model; new `context_visibility` (GPU) and `context::tests` (CPU).
- Review round (CONTEXT): the build round's GPU evaluator capped a pixel at
  8 partly covering or crossing planes and 24 region vertices, leaving the
  rest out silently (stacked cards leaked at their edges; a 1 px corner
  radius mis-covered its pixel, 225 instead of 229). Both backends now
  integrate each pixel by vertical slabs (design §5.1): no cap on planes or
  lines, and polynomial on the CPU (its subset expansion was exponential).
  Plan data: a pair's positions and an edge's origin are whole `u32`s.
  Corner chords are no longer capped at 512 per quarter (the 1/4096 px
  sagitta held only to a ~207 px radius); `Snap` reads the last texel past
  the far edge of layers wider than 16 384 texels;
  `testing::context_atlas_budget` is per thread. Cost (`context9`, Intel):
  compose 5.5 → 6.1 ms GPU per frame.
- Finish pass (CONTEXT), software backend: every byte of a 3D context (and
  of every composition run, which the same evaluator draws) is now decided
  exactly (D79, D82). Planes are D71-CORE's exact footprints: the corners
  are the exact conics, not chords. A certified `f64` tier decides almost
  every pixel. It clips the pixel exactly by the footprint lines and the
  depth lines where two planes cross, brackets each arc between its chords
  and tangents, and works in outward-rounded intervals. The exact evaluator
  decides whatever that tier cannot. Some edge, corner and crossing pixels
  change by one level (one test scene: 39 pixels). Abutting tiles of a
  layer now meet exactly (`seams`). Hit testing uses the same exact
  footprints. A 3D context is now one block of its run (D93): it goes by
  painting order against the run's other blocks, and by depth only inside
  itself. Cost: about 1 µs per pixel on the CPU (485×454 px: 231 ms, was
  116 ms, under load).
- Finish pass (GPUK), `wgpu`: 3D contexts and composition runs are
  decided by the same exact geometry (D79, D82). The CPU plans each one
  once and keeps it at rest: a pixel a boundary may touch (an edge, a
  corner's exact conic, a depth line) is cut into regions whose areas are
  enclosed (exactly for axis-aligned dyadic edges); every other pixel is
  tested at its centre in fixed point, which is exact there. The GPU
  folds the samples (now held in 2^24 units) and the destination as an
  integer enclosure and stores only bytes it proves; a pixel it cannot
  decide is reported (`log::error!`, `testing::undecided_context_pixels`)
  and stored as its lower end. D72 identity copies hold in runs. Filters
  with runs on: 618 → 2.6 ms a frame on Intel, 562 → 21 ms on llvmpipe;
  `context9`: 17.6 → 13.1 ms (Intel), 168 → 95 ms (llvmpipe). The CPU
  evaluator reads the same plan first (Filters on the software backend:
  108 → about 30 ms).
- Finish pass (RUNSON), composition runs and exact coverage (runs still OFF
  by default, `testing::composition_runs`):
  - No scene-size ceiling in the exact evaluator (D80): `MAX_PARTIAL` (12
    partly covering planes per pixel, an error past it) is gone. Planes
    whose edges in a pixel are straight are resolved by the arrangement of
    their lines; only planes with a corner arc in the pixel go through the
    inclusion–exclusion, whose memory is reserved up front (a genuine
    allocation failure is an explicit error).
  - An undecided pixel (D111's explicit errors) is no longer left
    transparent (software composite) or replaced by the build round's
    `f64` value silently (3D contexts and runs): it is logged, counted
    (new `testing::undecided_pixels`) and stored by its enclosure's upper
    store (D99's tie direction), or, with no enclosure, by the exact value
    at the pixel's centre.
  - Radii that overshoot their box are fitted by CSS's rule (scaled by the
    least side/sum), exactly; such a plane was refused and not drawn.
  - A corner arc that only touches a pixel (ends on its side) no longer
    sends the pixel to exact integration: a stretched rounded composite
    took minutes on the CPU (or overflowed the stack). The CPU 3D path no
    longer lays out chord polygons at all (a 4e20 px corner hung it).
  - Run assembly: a run ended inside a scope that draws nothing is still
    stored (glass over a source outside its group lost the source); a run
    ended by an iced draw in a layer opened after the run's elements is
    stored under that layer (a live member was covered by its parent).
  - Edge references moved to the runs' exact-area contract, each against an
    independent exact model (`coverage_reference` or exact polygon area):
    `backend` stretched masks, `layers` turned clip, `transform3d`
    perspective card. Pixel changes there are edge-only (e.g. a stretched
    corner pixel 240 → 243 on wgpu, the exact area 0.1046 against the
    ramp's 0.1206).

### Changed (item 4, build round PERF: a backdrop at rest is no longer remade every frame)
- A grouped pane with a backdrop filter (rounded, or with members) whose
  group surface is reused (the overview's Filters page at rest)
  re-recorded and re-filtered its unchanged backdrop every frame: nothing
  drew the full-resolution picture, so the store let it go and the next
  frame made it again. It is now kept for as long as the pane lives (its
  surface may be recorded again at any frame): a pane culled from view
  keeps it until drawn again or dropped. A reduced level that serves an
  ungrouped pane still lets it go (D103). Same bytes; llvmpipe's Filters
  page went from 5 filter passes a frame to none. Minified grouped panes
  (D103's open case) are covered by the same keep. Fail-first:
  `backdrop_rest` (rounded panes) and `backdrop_minified` (rounded and
  member panes) filtered every frame without it.
- Glass (review round GLASS): a canonical derivative (D56) is let go two
  frames after its glass was last drawn, and all of a dropped renderer's;
  they were aged only when canonical glass was drawn again. On the
  software backend every still pane over a shared derivative keeps its own
  resample (two panes over one source resampled every frame).
- Glass inside a recording (finish pass GLASS, G5): `frosted` drawn as a
  layer's own content or into a group's surface takes D56's canonical
  order in that recording's grid, placed through the recording's placement
  this frame, its blur's reductions anchored at the window's lattice; and
  a recording holding glass records again once what the glass read moves,
  is rasterised again or becomes placeable. It was placed as if the
  recording were the window and drawn only when the recording was first
  made (19–139 steps). Inside a layer, glass is part of that layer's own
  plane, under its members (as every own-plane draw is).
- Glass over a tiled layer (finish pass GLASS) takes the canonical order,
  cut to the pane (it filtered in the layer's cells and resampled: 2 steps
  on the software backend, 5–6 on Intel, off the lattice). A failed
  canonical build is no longer tried every frame (GL-R4). New testing hooks
  `glass_holding_records`, `canonical_glass_attempts` and
  `canonical_glass_fail_filter`.
- The overview's page bench (`LUMINATE_BENCH_PAGES`) gained
  `LUMINATE_BENCH_GPU=1` (each pass kind's GPU time per frame, D46) and
  `LUMINATE_BENCH_ONLY=<page,…>`. New ignored measurements in
  `perf_tests`: `measure_d85_store_cap` and `measure_source_byte_copy`.

### Changed (item 4, takeover 38 PERF: D46 GPU timestamps, D76 the composite's read through its stored bytes)
- wgpu, faster, same bytes: a composite now reads a GPU-local copy of its
  source's stored bytes (an `Rgba8Unorm` scratch texture, the source's mip 0
  copied just before the pass) and decodes each colour byte by one table
  lookup, where it decoded every tap's sRGB read by an 8-step search. The
  decode was most of the read: a Catmull-Rom read of 1024×768 took 5.2 ms
  of GPU time on Intel with the search and 0.82 ms through the bytes
  (llvmpipe: 93–165 ms against 41 ms). The values are the same for every
  byte (`tests/read_bytes.rs`, every byte of every channel, 48 placements,
  equal on Intel and llvmpipe; frame digests of part of the GPU test corpus
  equal with the path on and off: on Intel the sampling, seams, members,
  clips, review, extremes, culling, findings, glass_cache,
  corner_coverage, glass_tiles, overflow_cut, propagation and footprint
  files; on llvmpipe the last eight (3 420 frames); lod, differential,
  far_content, the gradient files, and llvmpipe for the rest were not
  compared). A source more than four times larger than
  what the composite draws keeps the search (the same values; a cost
  choice). The device now asks for 4 bind groups (WebGPU's minimum).
  Measurements: `docs/known-issues.md` "D65/D76 cost".
- New diagnostics (`testing`): `gpu_timestamps` (devices requested under it
  ask for `TIMESTAMP_QUERY` and time the crate's composite, 3D-context,
  filter and gradient passes), `take_gpu_timings` (collected
  asynchronously: never waits), `times_passes`, `GpuTiming`;
  `source_byte_reads` (the search path back, for comparisons) and
  `source_byte_copies`. A device made without the hook times nothing.

### Changed (item 4, takeover 38 BLEND: D85, one validity invariant; D90, `sharpness_ab` re-specified)

- D85: ONE definition of a valid stored premultiplied texel in 8-bit sRGB
  storage, decoded colour at most the alpha, in the new public module
  `iced_animate::premultiplied` (`srgb_cap`, `srgb_valid`, `srgb_store`;
  proved against exact integer arithmetic for every pair).
  `gradient::paint::srgb_cap` now returns it (same values).
- Every arithmetic store on wgpu stores its alpha to nearest, then each
  colour as the nearest byte VALID at that final alpha: the exact blend
  (`blend.wgsl`'s new `cap` table and `blend_store_colour`, in
  `blend_over_fixed` and the context's `blend_resolve`), the gradient
  quantiser (unchanged: it already capped), and the filter boundary's store
  (`effect::boundary::to_cache`). Byte copies (identity composites, the
  context's sample copy, the presentation conversion) keep their bytes, and
  transparent fragments are never stored.
- One-level changes, accepted (D85): a colour that reaches its alpha at the
  124 alpha bytes whose cap lies below the alpha's nearest byte stores one
  level lower than before (white at alpha 1: 12, was 13); a colour at a
  stored alpha of 0 stores 0 (it could store up to 3 levels before).
- The filter boundary's load takes the cap byte as white. At 30 alpha
  bytes the working bytes `A − 1` and `A` now share that byte (D74's
  one-to-one carry loses `A − 1` next to white there; question D100).
- D90: `sharpness_ab`'s resting-composite test holds the cached composite
  to an independent canonical blend of the actual cached texels, checks
  coverage and placement against the in-place draw at fractional positions
  and scales 1, 1.5 and 2, and asserts equality only where the operations
  are the same (empty and opaque pixels); the translucent edge difference
  between iced's hardware blend and the exact blend is printed, not
  asserted (Intel: 131 of 861 pixels at scale 1, one level). A second test
  at scale 1.25 found `Cached`'s logical bleed putting the resting texture
  half a device pixel off the grid there (D104, fixed in the build round
  below).

### Fixed (item 4, build round FIXUP: D104, D101, D102; D105 traced)

- D104: `Cached` pads its texture by its 2-pixel bleed made WHOLE device
  texels (`ceil(2 · scale)`; at 1.25, 3 texels rather than 2.5), so a
  resting `LayoutOnly` composite is a whole-texel copy at every scale; it
  was resampled (blurred) at 1.25, 1.75, 2.25. The texture is up to one
  texel larger at such scales. `sharpness_ab`'s widget-level test holds it
  at scales 1 to 2.25.
- D101: on wgpu the reduced levels of sRGB caches (glass, minified layers)
  are now exact and under D85: each texel's stored bytes are recovered from
  the read, averaged as the context resolve averages (alpha half up; each
  colour its linear mean, the nearest byte VALID at that alpha) and stored
  exactly. It averaged the hardware's decode in 16-bit fixed point and
  stored through the hardware's encode, unchecked (5 425 of 17 985 texels
  one level from the reference on Intel). Reduced levels may change by a
  level.
- D102: a layer's filter no longer runs again when only where or how the
  layer is composited changes (its transform, opacity, clip): the filter's
  stamp is what its output depends on (the layer's content, its members
  and where each lies in it, the filter, the texture's grid). A moving
  filtered layer or group ran its filter every frame. A layer that reads a
  named source through its placement keeps the old stamp.
- D105 (traced, by design): a headless renderer reset (not begun) and
  captured at a new scale captures nothing (`FrameError::ScaleMismatch`,
  an empty image); it was taken for "the first frame draws no text".

### Fixed (item 4, review round GATE: a layer minified past level 4)

- A layer one texture holds, minified past level 4 (`EXACT_LEVELS`)
  anywhere it shows, was read from its texture's exact reduction while the
  same layer in tiles was assembled from areas drawn two levels finer:
  the two showed it a few levels apart (89 and 160 pixels by more than 2
  levels at 0.75/32 and 1/32 on the software backend). Such a layer is now
  drawn in tiles whether or not one texture holds it, as a minified group
  is drawn in surface tiles; it goes back to one texture once no draw
  needs a level past 4. `overflow_cut` `a_layer_minifies_alike_past_level_four`
  runs on both backends (it was ignored).
- Removed the dead adapter check (`required_capabilities`, always `Ok`
  since the 3D context stopped multisampling) with its hook
  `testing::simulate_no_per_sample_shading`, which nothing read: the test
  built on it could not fail.

### Changed (item 4, takeover 37: D70, D72, D69 and the per-sample shading check)

- The contract, narrowed (D70): every blend luminate performs uses its
  canonical exact arithmetic; stock iced's own primitives (quads, text,
  images, meshes) keep iced's blending. Exact blending for iced's own
  primitives is remaining scope (it would mean replacing iced's rendering
  paths); see `docs/known-issues.md`.
- wgpu gradients now blend by the one exact blend too, in their own pass
  (`Primitive::render`) and in a layer of their own, so a gradient keeps
  its place among composites drawn before or after it (it was drawn under
  a composite drawn before it). The CPU-raster fallback blit likewise.
- No fixed-function fallback any more: a window whose surface is not 8-bit
  sRGB or lacks `COPY_SRC` draws its frame into an offscreen frame
  (`CACHE_FORMAT`, or the surface's own sRGB format) and converts it onto
  the surface at presentation (one pass, unblended). The window's engine
  draws in that frame format. A draw onto a target the exact blend cannot
  take (unreachable by construction) is refused and counted, never
  blended in hardware. `WgpuCompositor`'s surface type is now its own.
- D72: an identity composite (whole texels at unit scale, full opacity and
  coverage, transparent destination) stores the texels' bytes unchanged,
  iced-drawn texels whose colour exceeds their alpha included; every other
  composite holds its source to a premultiplied colour first (unchanged).
- D69: the quarter-pixel viewport overhang of D66 is gone (no luminate
  primitive draws under iced's viewport any more); an axis whose side
  reaches the device's texture limit is handed a quarter pixel inside it,
  so wgpu never refuses the viewport.
- wgpu needs per-sample shading (`DownlevelFlags::MULTISAMPLED_SHADING`)
  for the exact 3D context: an adapter without it (some GL ones) is now a
  clear device-request error, no fallback blend.
- The composite shader's unused sampler binding (group 0, binding 1) is
  removed.
- Testing hooks: `testing::identity_copies`,
  `testing::force_uncopyable_surface`, `testing::present_to`,
  `testing::presentation_counts`, `testing::write_texture_bytes`,
  `testing::simulate_no_per_sample_shading`; `testing::blend_counts`' last
  field now counts refused draws (was fixed-function fallbacks).

### Changed (item 4, takeover 36: D67 and D61, one exact blend on wgpu)

- wgpu: every composite (layers, groups, tiles, glass panes) and every 3D
  rendering context now blends by ONE operation in the shader
  (`shader/blend.wgsl`), in place of the hardware's fixed-function blending
  (which does not round to nearest on Intel or llvmpipe and decides ties
  by adapter): source-over in linear light on premultiplied values, in
  exact integer arithmetic; each store is the nearest 8-bit sRGB-encoded
  byte (ties up), alpha stored linear; a stored byte is read back decoded
  exactly (the hardware's sRGB decode snapped to its byte, then a table).
  A 3D context blends each MSAA sample in plane order the same way
  (two sample targets, ping-pong, GPU-local) and resolves the four samples
  exactly in linear light. Flat and 3D composition of the same content are
  byte-identical on fully covered pixels (`tests/context_rounding.rs`).
- The destination is read through a copy of the target made just before
  each composite's own pass (`copy_texture_to_texture`), never from the
  CPU. Composites now draw in `Primitive::render` (their own pass), not
  `Primitive::draw` inside iced's pass.
- Requirements: the wgpu device is requested with `max_bind_groups: 3`
  (was 2; WebGPU's minimum is 4) and the window surface with `COPY_SRC`
  when the surface allows it. A composite straight onto a target that
  lacks `COPY_SRC` or 8-bit sRGB storage falls back to fixed-function
  blending (warned once; counted by `testing::blend_counts`).
- Cost: see `docs/known-issues.md` "D67 cost" (extra copies and passes).
- Testing hooks: `testing::fixed_function_blend` (the old blending, for
  comparisons), `testing::blend_counts`.

### Fixed (item 4, takeover 37: D75, D74's proof, the filter tests' last exclusions)

- Glass over a filtered layer drawn in tiles now shows exactly what it
  shows over the layer in one texture (it was 1 step off on the software
  backend, 2 on wgpu, which a test allowed as 1). Two roundings differed:
  each tiled cell stored the corner cut on its own, and the layer's filter
  and the pane's blur ran as one chain with no store of the filtered picture
  between them. Each cell now runs the layer's own filter job (corners cut
  in the same job, in the same texel lattice as the one texture, the mask
  moved by whole texels only: `CornerMask::translated`), stores it, and
  the pane's blur reads that store. `tests/filter_tiles.rs` now demands 0
  bytes difference, also for translucent filters, repeated chains with
  blurs and shadows, and fractional panes (fractional layer places too on
  wgpu; on the software backend a tiled layer at a fractional place
  differs from one texture with no filter at all: `docs/known-issues.md`,
  D87). Cost: `docs/known-issues.md` "D75".
- D74: the filter's stored precision is documented as the contract (the
  working byte, carried one to one into wgpu's cache), with an exhaustive
  proof (`effect::boundary` `the_working_byte_is_carried_one_to_one`).
- Tests: `filters`' minified scene and the pixels on `frosted_compat`'s
  rounded arcs are no longer left out of the per-backend checks: the
  minified picture is checked stage by stage against an independent
  reduction model (`tests/space/reduce.rs`) and the resample model, the
  arcs against the pane's exact coverage. The minified scene's square is
  61 px (was 60) so its reduction mixes colours. New testing hook:
  `testing::last_filtered_reduction`.

### Fixed (item 4, build round GLASS: D56 canonical glass, D103)

- Glass (`frosted()` and a layer's `Backdrop::of` read as glass) takes
  the canonical order wherever its source lies off the device lattice (a
  fractional, scaled or turned placement, at any scale): the source is
  sampled into the device lattice, stored once, then filtered there, and
  the pane reads the result as a whole-texel copy. Glass used to filter in
  the source's texels and resample the filtered result: on wgpu
  `invert(1)` over a red step read 188 where the canonical order gives 79
  (109 steps), and on every backend glass and a layer's grid read differed
  by a few steps off the lattice. Glass now equals the grid byte for byte
  there, and the derivative is still shared and cached (moving a pane
  costs no filtering). A blur's radius is applied in the pane's device
  pixels (the reader's units) on that path.
- The interim routing of takeover 38 (a named read off the lattice drawn
  in the pane's grid instead of as glass) is removed.
  `testing::unrouted_glass` is now a no-op; new
  `testing::canonical_glass_everywhere`, `canonical_glass_builds` and
  `canonical_glass_held`.
- D103: a layer's backdrop filter drawn minified no longer records and
  filters its backdrop again every frame at rest (it did once per frame:
  the full-resolution backdrop, which only the kept reduced level is drawn
  from, was let go and then made again). New
  `testing::backdrop_filter_runs`.

### Fixed (item 4, takeover 38 GLASS: D84, interim D91)

- Superseded by the build round's canonical glass (above): a layer's
  backdrop read of a named source off the device lattice was read in the
  pane's own grid when its chain did anything or its quality was not
  bilinear, and `testing::unrouted_glass` kept the old glass order for
  the tests.

### Fixed (item 4, takeover 38 FILTERS: D87, D88)

- D87: a cached layer in tiles at a fractional layout place now draws
  exactly what it draws in one texture. At rest, `PixelSnap::LayoutOnly`
  (the default) snaps the composited origin and the image moves with it;
  the tiles recorded the content at its unsnapped place instead, a fraction
  of a texel off (up to 141 steps at the edges on the software backend).
  `tests/filter_tiles.rs` holds tiles, one texture and an independent model
  of the snapped place to 0 bytes, and the D75 glass test now covers the
  layer at fractional places on the software backend too.
- D88: a filtered layer drawn minified no longer runs its filter again
  every frame. It keeps only the reduced level (the full-resolution
  filtered texture is let go) and runs the filter only when its input, the
  filter, the level, or a magnification needs it. Glass over it keeps the
  full-resolution picture while it reads it, and now actually shows the
  layer: a pane over a minified filtered layer used to show none of it (the
  picture glass reads was never placed). Changed testing hook:
  `testing::FilteredReduction` gains `filtered`; new `testing::filter_runs`.

### Fixed (item 4, takeover 36: D64)

- wgpu: translucent pixels a CSS filter or a pane of glass reads or writes
  came out wrong (red glass over white showed `[220, 170, 170]`). The
  filter executor works on premultiplied ENCODED values, as the software
  backend stores them, but wgpu's caches hold linear light premultiplied,
  then encoded. Every wgpu filter path now converts at its load and its
  store through one exact table (`effect/boundary.rs`): a cache texel
  un-premultiplied in linear light, encoded and premultiplied again; a
  result rounded as the software backend stores it, then carried back.
  Opaque texels are unchanged, and opaque sources now filter to the
  software backend's bytes, carried into wgpu's storage, byte for byte
  (`tests/filter_boundary.rs`).
- Testing hooks: `testing::filter_load_from_cache`,
  `testing::filter_store_into_cache`, `testing::GpuFilters::for_caches`.
- Tests: `filters` `both_backends_filter_alike` and `frosted_compat`
  `gpu_frosted_pictures_match_the_software_backend` compared the backends
  within a step; after D64 they differ only by D62's blending spaces. They
  are replaced by per-backend references (`each_backend_filters_against_
  its_own_reference`, `each_backend_frosts_against_its_own_reference`):
  the software backend's stored texels, carried into wgpu's storage and
  composited in each backend's own space (`tests/space`). The minified
  filter scene is left out of the exact check (a minified composite).

### Fixed (item 4, takeover 35: D66)

- wgpu: a composite or a pane of glass could lose its last device column
  or row at a fractional scale (seen on Intel at 1.25: a tile's last
  column, so tiles and their one texture differed by up to 150 levels).
  iced sets a primitive's viewport to its bounds times the scale,
  unrounded, and the round trip through logical units left it a few ulps
  short of whole pixels (132 → 131.99998). The bounds now overhang the
  drawn pixels by a quarter device pixel; iced's rounded scissor still
  cuts exactly at them.

### Tests (item 4, takeover 35: per-backend references after D62)

- A shared independent reference (`texture_cache/tests/space`): the sRGB
  transfer in `f64` and each backend's blending space. Tests that compared
  the backends with each other or against encoded-space constants now check
  each backend against it: review's overflow and snap-in-a-context tests,
  backend's fractional edge, stretched masks and overhanging pane, seams'
  tiled group, feedback_lifetime's one-step reference.
- cross_scene: the faint sources that hide draw order are fainter (1e-5):
  in linear light 0.0005 moved dark values by up to 2 levels. New
  `faint_paint_is_invisible` checks the premise over every grey.

### Removed (item 4, takeover 33: D60) — breaking

- The `web-colors` feature of `iced_texture_cache` and `iced_luminate`
  (default until now). Colour is gamma-correct: iced hands linear colours to
  wgpu. An application must turn iced's own `web-colors` (an iced default)
  off in its `iced` line, disabling iced's defaults and re-listing what it
  needs; a build with it on now fails to compile with a message naming the
  fix (D63). Each backend keeps one blending space for flat and 3D content
  alike (D62): wgpu blends in linear light, iced's `tiny_skia` (stock iced)
  in encoded sRGB. Visible on wgpu: translucent colour, antialiased edges,
  opacity and blurs now blend in linear light (lighter mid-tones at edges
  and in translucent overlaps); the software backend blends as before. The
  two backends now differ for translucent colour by design, each exact
  within itself; no cross-backend byte equality is claimed.
- The compositor no longer prefers non-sRGB `Bgra8Unorm`/`Rgba8Unorm`/
  `Rgb10a2Unorm` swapchains: it takes the first usable sRGB format, else the
  first usable one with a warning.

### Changed (item 4, takeover 33: D58)

- Every cache texture on wgpu has one format, the new
  `iced_texture_cache::CACHE_FORMAT` (`Rgba8UnormSrgb`), whatever the window
  presents to. Recordings render through an `iced_wgpu` engine of that
  format (the window's own when it presents to it, else a second engine
  with its own glyph atlas and pipelines); filters, reductions, hashes,
  texture comparisons and a 3D context's samples are stored in it; only the
  last composite onto the window uses the window's format. Before, caches
  took the swapchain's format: a `Bgra8Unorm`, `Rgb10a2Unorm` or float
  swapchain changed every cache's bytes. `tests/cache_format.rs`.
- `testing::force_target_format` and `testing::texture_format` (test hooks).

### Changed (item 4, takeover 32: D59)

- A `preserve-3d` context drawn by the software backend rounds as the GPU's
  multisampled target stores it: each of a pixel's four coverage samples is
  stored to 8 bits, to nearest, after each plane's blend, and the resolve's
  average is rounded once (D57's precision contract). Before, the planes
  were composited in `f32` and rounded once at the end. Visible: pixels
  under two or more translucent planes, and partly covered edge pixels, may
  change by 1 step; a flat-equivalent context now draws as the flat scene
  except where a blend lands on an exact half step (`docs/known-issues.md`,
  D61).

### Fixed (item 4, takeover 31: D57.0)

- A layer reading a named source (`Backdrop::of`) as a group (rounded
  corners, opacity below one) now draws exactly what the same read as glass
  draws at whole positions; before, a blur whose reductions halve (σ about
  6 and up) differed by up to 1 step. Both paths now anchor a blur's
  reductions at the device lattice's origin rather than at their own
  texture's corner; a pane's backdrop input is grown to whole reduction
  blocks. Visible: halved blurs under glass placed at whole positions, and
  pane backdrops, may change by 1 step.

### Fixed (item 4, takeover 29: D54, D55)

- An explicit `FilterQuality::Snap` now reads the nearest texel for every
  device pixel wherever the composite lands — turned, skewed, scaled,
  under perspective, in a 3D rendering context's plane, in tiles, as a
  group's surface and as a reader's snapshot read — on both backends;
  before, wherever the geometry could not be snapped, it blended
  neighbouring texels with one bilinear tap (as `Bilinear` does). The
  geometry is still snapped where it can be. A `Composite` built with
  `Snap` counts as explicit. The automatic tier of a software adapter
  (`Snap`) keeps its bilinear reads; it still snaps the geometry.
  Visible: a turned or scaled explicit-`Snap` layer's content edges are
  now hard steps (no partly covered pixels where the texture itself steps
  to transparent).
- New provided method `TextureRenderer::read_quality`: the renderer's
  tier as a composite should read it (the automatic `Snap` as
  `Bilinear`). luminate's fading scrollable and animated text composite
  with it.

### Changed (item 4, takeover 28: D44 R2's read object, D52.3)

- Every composite read texel by texel (group surfaces, tiles, snapshot
  reads, glass cut from a tiled layer) and every software composite now
  finds the texel a device pixel reads through one read object built in
  `f64` (`read::ReadMap`): anchors at the layer's corner as integers, the
  rebased map rounded to `f32` once, evaluated in a fixed, guarded order
  with the exact division on wgpu (`composite.wgsl` `read_point`) and the
  same order on the CPU (`resample.rs`). Positions no longer depend on a
  device pixel's distance from the target's origin or on which partition
  draws it.
- The whole-texel copy is decided exactly (D52.3): only where the `f64`
  map is an integer translation at unit scale. The `1e-4`/`1e-3`
  tolerances of takeover 26 are gone; a composite a hair off a whole
  texel is now resampled.

### Fixed (item 4, takeover 26: D49, D50 with Q-R1, D48)

- A group moved by its layout alone, its texture kept, now joins its
  members again, so the clips their attachments hold (a stock `Stack`'s
  layer over the group's box) follow it: a member overflowing the box is
  cut where the group is, not where it was (up to 127 steps before).
- A pane over a named source drawn into a recording its owner placed this
  frame (a group's surface or its tiles) reads in its grid, not as glass,
  which there mixed two frames (D44 Q-R1). A cross-scene feedback cycle
  whose two chains start from different colours now alternates between
  two frames and keeps asking, as feedback that reaches no fixed point
  does (D12); one whose chains start alike settles.
- wgpu: a group's surface in one texture is read texel by texel through
  the explicit sampler at the composite's quality, as its tiles are, no
  longer through the hardware's bilinear filtering (within 2/255 of it):
  one texture and its tiles are byte for byte alike. Where each device
  pixel lands on one texel centre (a whole-texel translation), such a
  surface and every tile read that texel alone. Slower on software
  adapters (llvmpipe, measured by wall clock: see known issues).

### Fixed (item 4, takeover 25: D44 P1 and P2, a lattice independent of storage)

- A group's surface, its surface tiles, glass cells, filtered chunks, a
  pane's grid backdrop and a 3D pane's backdrop are recorded as windows of
  their logical target's one texel grid (`record_in_grid` with the
  target's own translation), not each from its own `f32` corner: a group
  in tiles of any side shows the bytes of the group in one texture
  (tiny-skia; on wgpu tiles of every side alike, and one texture alike
  under exact sampling, see known issues).
- What a composite or a 3D context drawn inside such a window notes of
  its placement is in the window's own pixels (`own_logical`,
  `in_own_pixels`), so glass over it still finds it.
- A snapshot reader drawn into a group's surface is placed by this
  frame's composite of that surface, the same for every tile (a placement
  stack), not by where its tile was last composited; a surface holding
  one is recorded again when its placement changes.
- New test hooks: `testing::force_surface_tiles`, `testing::force_grid_reads`.

### Changed (item 4, takeover 24: D43, a snapshot read's quality)

- A pane reading a named source's snapshot in its own grid samples the
  snapshot with its own `filter_quality` (`Bilinear`, `CatmullRom`; `Snap`
  reads one bilinear tap, its kernel), no longer bilinear whatever it
  asked for (takeover 23) nor the adapter's tier in its place (before).
  The read stays explicit, texel by texel in the snapshot's one grid, for
  a snapshot in parts and in one texture alike: equal within each backend
  per quality (`snapshot_tiles`, tiny-skia, AMD, llvmpipe). Glass does not
  sample the source before it filters (it filters the snapshot's own
  texels, then reads the result bilinearly); its quality comes with D44's
  canonical order, which resamples the snapshot with the reader's kernel
  before filtering.

### Fixed (item 4, takeover 23: D42's wgpu reads)

- A snapshot read on wgpu depended on how it was held and on the path
  reading it. In one texture it was read through the hardware's bilinear
  filtering, whose weights the adapter rounds, while its parts were read
  texel by texel: 1 step apart at 1.25. The grid path read it through the
  adapter's filter tier (Catmull-Rom on AMD) where glass reads it
  bilinearly: up to 26 steps apart at the source's edges. Every snapshot
  read is now bilinear and texel by texel in the snapshot's one grid.

### Fixed (item 4, takeover 22: D28 and the glass/grid gap)

- **D28:** a snapshot taken in tiles or parts at a fractional scale held
  other texels than one texture (about 600 values off by 1 at 1.25). Each
  part is now recorded in the snapshot's one device grid (new required
  `TextureRenderer::record_in_grid`), so every partition holds the same
  texels on tiny-skia, AMD and llvmpipe.
- A pane's backdrop drawn in its own grid showed over the whole texel its
  box ends in; it is now cut to the box as glass is. Glass and the grid
  differed by up to 113 steps there at 1.25.
- Backdrop textures cover their box in whole texels rounded outwards
  (`ceil`), not to the nearest.

### Added, changed and removed (item 4, takeover 21: D35)

- **`iced_luminate::application`, `iced_luminate::daemon` (new):** iced's
  `application` and `daemon` (iced's own builders are returned) with every
  window's view under its settling root, keyed by the window's
  `window::Id` for a daemon, and every message `update` processes counted
  as work for the windows' frames. Started from them, an application has
  the settling mechanism with no wiring of its own, complete for what the
  root can observe (iced's runtime-only redraws stay unobserved:
  `docs/known-issues.md`). The overview example uses `application`.
- **`iced_animate::settle::root`, `settle::Root`, `settle::message`
  (new):** the window's settling root, the only widget that asks a window
  for settling frames; it sees every shell of its window (the root shell
  last, every overlay through its `overlay()`), so every request it reads
  is genuine. Work: any event the interface receives, a view built anew
  or a message processed between frames, the last update pass's
  `NextFrame` or a reached `At`. An `iced_animate` `Host` at the top of a
  view is a root; a root inside a root passes through. Before (D34), a
  window without a `Host` at its root could take a frame some widget
  after every layer, an unrelayed overlay or a task asked for as
  settle-only, and stay soft-edged once idle.
- **Window identity (D35):** the record is the root's widget state, which
  iced keeps per `window::Id` and drops with the window; a root given an
  id starts afresh in another window's interface. No renderer address or
  frame instant identifies a window any more.
- **Changed (migration note):** a root is now required. Layers of
  `iced_texture_cache` and bare shapes no longer schedule settling frames
  on their own: inside no root (`iced::application` with neither
  `settle::root` nor a `Host` around the complete view), a window draws
  no settling frame. To migrate, start the application with
  `iced_luminate::application`/`daemon`, or wrap the complete view in
  `settle::root(None, ..)` (`settle::root(id, ..)` in a daemon's view) or
  a top-level `Host`. Only the last update pass of a frame counts, as in
  iced.
- **Diagnostics (D38, D41, new):** an ask outside every root is warned
  about once per thread, naming the fixes, and counted
  (`settle::unserved_asks`); roots keyed by one window's id acting side by
  side are warned about once and counted (`settle::duplicate_roots`).
  The contract is one outermost root over the complete view; a `Host` or
  root over part of a view serves only that part.
- **Removed:** `settle::Relay`, `settle::Scope`, `settle::scope`,
  `settle::overlay` and the relay hooks (`rebuilt`, `laid_out`, `drawn`):
  a participating widget only calls `settle::ask` (and `settle::capture`
  around content it passes asks on for). `Shape` and layers keep no
  settling state; `Host` keeps its root's.
  Tests: `luminate/tests/settling_entry.rs` (CPU and `gpu::`, the entry
  points under a headless copy of `iced_winit`'s loop), the
  `settling_probe` example (iced's real loop under Xvfb),
  `texture_cache/tests/settling.rs`, `iced_animate` `settle` unit tests.

### Fixed and documented (item 4: D36)

- **Embedded scrollbar gutter (D36, D37):** on a vertical or horizontal
  `Scrollable` with `Scrollbar::with_spacing`, the gutter is decided from
  each layout's content and limits alone: laid out without the gutter, kept
  if the content fits, else laid out again with the gutter. Before, as in
  iced 0.14, the previous layout's choice was tried first: content that
  overflows only *with* the gutter settled with or without it depending on
  history (a fresh scrollable with it, one resized from wider without), and
  content that overflows only *without* it (narrower content is shorter,
  such as a kept aspect ratio) alternated on every relayout. Now the first
  gets no gutter and the second keeps it, from any history. The
  scrollable's state no longer holds a gutter flag. Tests:
  `texture_cache/src/widgets/scrollable/gutter_tests.rs`.
- **`scrollable::Gutter`, `Scrollbar::with_gutter`, `Scrollbar::gutter`
  (new; re-exported by `iced_luminate::widget::scrollable`):**
  `Gutter::Always` reserves an embedded scrollbar's gutter whether or not
  the content overflows, for a content width that does not change as the
  content grows and shrinks. Opt-in: `Gutter::Auto` (above) is the
  default, setting spacing alone keeps it, and on a floating scrollbar
  (no spacing) the policy has no effect.
- **`Pager::lock_height` (D36):** documented as explicit state: the one
  height it keeps, when it is taken again (at rest, page or width
  changed), what it does not follow (the page's own height, the available
  height: cut and restored, not measured again) and what resets it (lock
  off, no pages, a new tree). New tests for each of these.

### Added and fixed (item 4, takeover 20: D34)

- **Settling-frame accounting (D34):** a frame that some other request
  also asked for is no longer taken for settle-only, so its settling asks
  are honoured: an overlay's request (`settle::overlay`, new; `Host` and
  layers relay their content's overlays), an `At` request due by the
  frame, and a layout an event invalidated out of every relay's sight
  (`Relay::laid_out`, `Relay::drawn`, new; counted once in a row). Before,
  such a window could stay soft-edged, or composited as in motion, once
  idle.
- **Window identity (D34):** relays hold their window's record instead of
  looking it up by renderer address: a window made anew at a reused
  address no longer inherits the old one's state (its first settling ask
  was dropped), a window whose renderer moved no longer honours an extra
  ask, and a closed window's record goes with it (no 32-window table).
- The participation contract for history-dependent widgets is documented
  on `iced_animate::settle`.
  Tests: `iced_animate` `settle` unit tests, `texture_cache/tests/settling.rs`
  `mixed_causes_settle` (CPU and `gpu::`).

### Added and fixed (item 4, takeover 19: D32 and D33)

- **D32, settling frames:** `iced_animate::settle` (new): a frame that
  draws something soft-edged as moving asks for one frame after it.
  `Shape` asks from `update` when its box moved (its snap rule is
  unchanged); layers pass on their content's asks and ask for themselves
  when composited in motion or, on wgpu, when recording content that drew
  soft-edged. One relay record per window coalesces the asks, and no ask
  is honoured in a frame only settling asked for (termination for any
  layout cycle). `Host` and `Shape` now keep widget state (a
  `settle::Relay`). This also fixes the same gap for a layer's own origin
  snapping and motion supersampling, on both backends: a layer moved by a
  discrete change stayed composited as in motion in an idle window.
  Tests: `texture_cache/tests/settling.rs`, `iced_animate` `settle` tests.
- **D33 (wgpu):** a parent layer was charged with a nested layer's soft
  quads and recorded twice; and a parent's first-draw warm-up re-entered
  nested layers (tripling the first frame's traversal). Soft quads are now
  attributed to the layer that holds them, a warm-up does no work of its
  members, and a display list is captured again only when its first
  capture drew by history.

### Changed (item 4, takeover 18: D31)

- **D31, closure at N + 1:** a snapshot source whose widget state leaves the
  tree is kept, with nothing but its node, for its renderer's next frame
  boundary, which takes it as the frame before completed it. Frame N, which
  removed it, still reads frame N − 1's source, and frame N + 1 reads it
  closed. That frame asks for the next one, so an idle window publishes the
  absence too. A source made anew under the same renderer with the same
  cache (a new column around it, another `Stack` slot, a whole new
  interface) is never published closed: continuity goes by the source
  (store and texture), not its widget state. A new renderer is a
  registration of its own. Glass reading such a source live reads it as
  gone, as before. `cross_scene` `a_closed_source_reads_nothing` now expects
  the source on the removal frame (it expected the page). New tests:
  `a_source_made_anew_reads_on`,
  `a_source_removed_then_drawn_again_reads_each_frame_before` (a layer and
  a 3D context's root, two readers) and
  `a_new_interface_reads_on_and_a_new_renderer_starts_anew`. New
  diagnostic: `testing::closing_sources`.

### Fixed (item 4, takeover 17: D29 and D30)

- **D29:** a member of a flat layer turned in 3D kept its depth through the
  turn: `translateZ(40px)` under `perspective(200px) rotateY(50deg)` moved
  it about 31 px, out of the parent's plane, where iced's `Stack` layer
  clip cut it away whole. A flat layer's map for its members now flattens
  their depth into its plane (`node::flattening`, `map · Z` with `Z` the
  identity `flattened()`, CSS `transform-style: flat`); a 3D context
  inside such a layer orders its planes in its own space
  (`node::own_depth`). Tests: `transform3d`
  `a_flat_parent_flattens_its_members_depth` (un-ignored, now with luminate's
  `stack`, three turns, both depths) and
  `a_context_in_a_flat_parent_is_ordered_then_flattened`.
- **D30 (wgpu):** a texture recorded on a `Shape`'s first draw kept its
  soft (unsnapped) edges, one recorded later was snapped, so after member
  states were made anew a retained window read up to 105 steps off a fresh
  one at scale 1.25. A layer's first pass over new widget states is now
  preceded by one with primitives dropped (`Layer::first_draw`), and a pass
  that drew quads unsnapped while snapping is on records again once its
  content holds still (`Layer::settle`); wgpu only. Test: `snapshot_tiles`
  `gpu::a_window_with_history_equals_a_fresh_one`, and
  `gpu::every_boundary_…` is green.

### Fixed (item 4, takeover 16: D26 and D27)

- **D26:** the frame boundary after a member left a source's `Stack` (or
  two members swapped) took the source without the members whose widget
  state iced made anew that frame; a snapshot now holds the source's
  members as the frame before drew them.
- **D27:** one `TextureCache` drawn by several windows' renderers is noted
  for glass and snapshot reads once per renderer: a 3D context's snapshot,
  read as flat in every window but the one that drew it last, is read as
  each window drew it. A dropped renderer's notings are let go of at the
  next boundary.
- New diagnostics: `testing::snapshot_members` and
  `testing::glass_registrations`.

### Changed (item 4, takeover 15: D22, D23 and the store identity guard)

- **D22:** source snapshots live in the renderer's texture store
  (`SnapshotStore`), freed with it. Identities are generation-aware: a
  store's id (`TextureRenderer::frames_of`) is never reused, and a
  reader's handle to a dropped store names nothing, so a renderer created
  where a dropped one lay inherits nothing. Breaking for implementors:
  `TextureRenderer::snapshots` is a new required method.
- **Store identity guard (D21 review Q10):** a renderer takes and reads
  only sources it drew itself. A `Backdrop::of` (or glass) naming a source
  only another window's renderer draws reads transparent, with one warning
  per reading renderer and source unless it is explicitly published across
  windows. D15 now carries completed immutable snapshot versions through a
  publication domain; D21's explicit mapping places them in the reader.
  `publishing`, `PublicationScope`, `Publisher`, `with_publisher` and
  `with_mapping` are the public integration points. Formerly another
  window's boundary could take the source into its own store, placing it as
  if that window's pixels were its own. A cache drawn by two windows reads
  each window's own version, never one chosen by a registry's order.
- **D23:** a snapshot past one texture is taken in copy-on-write tiles of
  512 texels. A boundary takes again only the tiles a change damaged
  (members joining, leaving, moving, resizing, changing; their filters'
  reach; the own plane; overflow; the grid's origin moving damages all).
  The rest are shared with the published version, which is never written.
  A tile still held by a reader or a transfer is never recorded into.
  Snapshots that fit one texture are unchanged (one texture, read as
  glass). Equal to a full copy byte for byte on CPU, AMD and llvmpipe.
- `testing`: `snapshot_probe`, `store_address`, `snapshot_tiling`,
  `snapshot_stats`, `hold_snapshot`, `foreign_source_reads`.

### Changed (item 4, takeover 14: D19, source-owned snapshots)

- **Visible, timing:** a `Backdrop::of` read of a source in another scene
  of the window, or of a source holding the pane (feedback), reads the
  source's own frame-boundary snapshot: the source as the previous frame
  completed it, over its whole extent, the same for every reader and every
  draw order, sampled where the reader lies now. Formerly a cross-scene
  read was live (what the source last drew, so draw-order dependent), and
  a feedback pane read a capture of its own previous rectangle (a moved or
  resized pane read transparency past it).
- **First frame:** a source with no completed frame (the window's first
  frame, a source just added) has no snapshot: its readers draw a
  transparent backdrop for that frame, their content drawn, and ask for
  the next. A reader added while its source has been drawn reads the
  snapshot from its first frame.
- Glass (`Surrounding`, plain layer, rectangle) over a snapshot read reads
  the snapshot's texture with the cached derivative, shared by its readers.
- Fixed on the way: a cross-scene cycle of feedback reads never stopped
  asking for frames (each read took the frame the other asked for as
  unasked); a 3D context root read across scenes lost its panes'
  backdrops.
- `TextureRenderer::recorded_of` (new required method): a texture's last
  recorded size and scale. `testing::snapshot_counts`.

### Changed (item 4, takeover 12: D18)

- **Visible:** a `preserve-3d` layer with a `filter` other than `none`,
  identities such as `invert(0)` and `blur(0)` included, is drawn flat,
  as with D16's backdrop filters. This changes an approved plan point:
  formerly only a list that changes something flattened the layer (by
  grouping it), and an identity list left it a 3D context. CSS
  Transforms 2 §7.1 lists `filter` "other than none"; Chromium and
  Firefox draw `filter: invert(0)` flat. An identity list still filters
  nothing and does not group; the authored `transform_style` is kept, so
  back at `none` the layer is 3D again.

### Changed (item 4, takeover 10: D16)

- **Visible:** a `preserve-3d` layer with a backdrop filter other than
  `none`, identities such as `invert(0)` and `blur(0)` included, is drawn
  flat. Its members go into its plane in paint order, and it still takes
  part, as one plane, in its parent's 3D context.
  - Formerly it stayed a 3D context. In
    `tests/backdrop_flattens.rs`, a square brought towards the viewer
    showed in front of one painted after it (180 steps at 1 160 px).
  - The authored `transform_style` is kept: back at `none`, an
    animation included, the layer is 3D again.
  - Chromium draws such a layer the same way. This is an
    interoperability choice: CSS Transforms 2 §7.1 does not list
    `backdrop-filter`, and fxtf-drafts#357 is open.

### Changed (item 4, takeover 9: D13)

- **Visible:** glass (`frosted`, and `Backdrop::of` read as glass) draws
  the filter's spill past its source. Its derivative covers the source
  (members' overflow included) grown by the whole chain's reach — each
  blur's support under the error budget, each drop shadow's offset and
  blur — instead of being cut to the source's texels; glass over a tiled
  layer cuts its cells over the same extent, and a derivative too large for
  one texture is read in cells rather than cut. Formerly a pane of glass
  showed what lay beneath where a blurred source's edge would have
  spilled: up to 86 steps of 255 from the true Gaussian there
  (`tests/frosted_compat.rs`, the 40 px square under σ 6; over the whole
  pane the glass is now within 0.94 steps of it). A layer reading a named
  source no longer changes where its filter draws when it gains corners,
  opacity or members (and with them the pane's grid path): before, 667 px
  of spill appeared past the source when 12 px corners were added; now the
  two agree outside the corners' squares, within the one step a group's
  extra composite rounds (`tests/glass_reach.rs`).

### Added and fixed (item 4, takeover 7)

- `TextureRenderer::compare_textures` and `take_changes` (required): an
  exact comparison of two textures, decided at once on the CPU and as an
  asynchronous GPU change reduction on wgpu (D12); and
  `TextureRenderer::frames_of` (provided). Feedback reads of
  `Backdrop::of` (D8) stop only at an established fixed point, never on a
  hash, and keep running when they do not settle.
  `testing::feedback_never_same`.
- Fixed: a layer replaced in its slot by a layer of other content kept
  drawing the old content's texture (iced keeps the widget's state while
  the tags match): a layer now records again when its content's widget
  tree changes shape. Also at HEAD 2504116 (600–775 px).
- Fixed: one window's frame boundary published and compared another
  window's feedback reads; and a feedback read's redraw request made the
  source holding it record itself again every frame.

### Fixed (item 4, outside review round 1: filter arithmetic and GPU resources)

- The wgpu filter pipelines' intermediate pool kept every size it was ever
  asked for (eight per size, never released): a resized or animated blur
  piled up `Rgba32Float` textures for the renderer's lifetime. Intermediates
  and buffers now share a byte budget (256 MiB, least recently returned
  released first) and are released after 60 unused frames
  (`testing::filter_pool_bytes`, `FILTER_POOL_BUDGET`).
- A mirrored (backdrop) blur extended its box by the blur's reach in an
  intermediate that could pass the device's largest texture side (an
  8 192-texel box with `blur(1px)` asked for 8 200 and panicked). The
  mirrored box is now read through a periodic representation: no
  intermediate is longer than the box, and the result is the same bit for
  bit. Every intermediate's size is checked before it is allocated; one
  past the limit (real or `simulate_max_texture_size`) runs the job through
  the CPU executor instead, loaded and stored by the same shader in tiles
  within the limit: the same bytes, never a panic or an omission.
- `blur(1e20px) brightness(1000)` panicked (capacity overflow): a plan
  made the exact level's taps (about `14σ`) before checking its work
  bound. The exact level's work is now known from σ first
  (`Axis::exact_work`); such a chain runs its most exact reduced level, its
  error bound reported (`meets_budget` false).
- A filter region with nothing to draw returned a pooled intermediate's
  leftovers on wgpu (after filtering one white texel, a target at
  (100, 100) read 94 for every channel): every intermediate is now drawn or
  cleared, and an empty region's store reads nothing.
- The CPU executor evaluated the passes before each drop shadow twice, so
  a chain of shadows took exponential time (eight shadows on one texel
  computed 164 143 texels where 9 608 are needed).
  Each pass now runs once over the region the rest of the chain reads,
  bit for bit as before.
- A large rounded corner's coverage lost its precision (radius 1e8:
  0.318 where the area is 0.028): the closed-form antiderivatives of size
  r² cancelled. The area is now computed in the texel's own coordinates with
  no large subtraction, within 1e-14 of an independent double-double
  quadrature (`filter_reference::disc`) for radii 1 to 1e9; both backends
  use it.

### Fixed (item 4, outside review round 1: backdrop capture and 3D backdrops)

- A `Surrounding` backdrop was captured over the filter's output extent,
  not the input it reads: a drop shadow cast 20 px right of a pane at
  x 40–80 never showed a stripe at x 30–35 (page white where blue was due,
  both backends). Captures now cover `FilterList::input_for` of the box
  (new), in 2D and 3D alike.
- In a `preserve-3d` context: a later backdrop pane read earlier panes
  without their backdrops (two overlapping `invert(1)` panes gave
  `[55, 215, 235]` where flat gives `[200, 40, 20]`); a pane's own filter
  ran before its backdrop was put under it (backdrop and filter inversions
  left the backdrop inverted); `Backdrop::of` on a plane drew nothing
  (the background unchanged); and the context's root lost its own
  backdrop. All now draw as the same scene drawn flat
  (`tests/backdrop_equivalence.rs`, a 3D-against-flat matrix of every
  backdrop and filter feature on both backends). Glass over such a context
  now reads its planes with their backdrops (215 steps before).
- Glass whose derivative is too large for one texture over a texture no
  layer drew is drawn, read in cells of the texture itself; it was not
  drawn (logged).

### Fixed (item 4, takeover 5)

- A filtered layer whose picture is a group surface recorded that surface
  again every other frame at rest (freed after a frame unread, then
  recorded although its filtered texture was current), and twice in a
  changed frame: it is now recorded only when the filter runs again.
- The filter error bound undercounted a drop shadow's magnification of
  its input's error (3, not 2) and a matrix pass's own rounding (rows'
  magnitudes, later stages' gains).

### Changed

- **Breaking:** `TextureRenderer::filter_texture` is a required method
  (no default): a renderer outside this crate says how it filters
  (`iced_animate::filter::Plan::run` is the reference arithmetic) rather
  than draw a filtered layer as something it is not. `draw_context`
  implementations honour `ContextPlane::piece`.
- **Breaking:** `Frost` gains `filter` (a struct literal must name it) and
  is no longer `Copy`.
- **Visible:** glass (`frosted`) runs on the shared kernel — a true
  Gaussian, the same on both backends — instead of a downscaled separable
  Gaussian on wgpu and three box passes on `tiny_skia`. Measured against an
  independent `f64` true Gaussian (`tests/frosted_compat.rs`, the former
  pictures recorded before the change): the former kernel was off by up to
  48 steps of 255 at a source's edge, where it extended the edge's texels
  outwards — the true Gaussian reads transparency past the source, so a
  source's edges and corners now fade under the glass — and by up to 2.7
  steps two standard deviations inside (σ 8); the shared kernel is within
  0.94 steps everywhere measured. Radii under 0.82 texels, which drew
  nothing, now blur. The derivative is kept at the source's resolution
  (more memory for wide blurs). In a gamma-correct build both backends now
  blur the stored, encoded values; the former GPU chain blurred linear
  light, 18 % wider than requested.
- `Composite::filter` (the field) is `Composite::quality`, and the builder
  `Composite::quality`. The word "filter" is CSS's now (`Layer::filter`).
  `Layer::filter_quality` is unchanged. The old builder is removed (see
  Removed).
- `iced_texture_cache::Cached` is now `Layer` (`Cached` remains as a type
  alias, `cached(cache, content)` as `layer(content).cache(cache)`), and a
  layer's texture holds its **own plane** only: the layers inside its
  content are its members, composited separately, after it, under its map
  composed with theirs. Two deliberate behaviour changes follow:
  - Paint order: a member is drawn over its parent's whole plane, including
    the parent's content laid out after it (CSS's order for a transformed
    box), where it used to be baked into the parent's texture in tree
    order.
  - Re-recording: a member's move, turn, fade, warp or morph re-records
    nothing, and its content invalidation re-records only its own texture;
    the enclosing layer's texture is no longer invalidated by either.
  - Pages: `Pager` and `ContentStack` make each page a layer, so a layer
    inside a page is a member of the page's layer rather than baked into
    a texture of the pager's; a slide inside a layer no longer re-records
    the layer around.
  - Content too large for one texture is recorded in tiles of its visible
    part through its own drawing, text editors and canvases included, and
    drawn as one layer — transformed, clipped, faded, warped, morphed,
    ordered in 3D and hit-tested as a whole, with no seam between tiles —
    instead of upright in place (or, as a member, not at all). Tiles that
    come into view are recorded the same frame; those that leave are
    dropped. Far or minified parts (perspective, a genie, a morph) take
    coarser levels of detail, so any visible region fits 64 tiles; a tiled
    group's surface is in tiles too, recorded only where it comes into
    view or changes.
  - Composites on wgpu read their textures at each fragment's own device
    position, on whole-pixel primitives. A tile, or a surface of part of a
    layer, is read texel by texel (`textureLoad`, `f32` weights), so the
    same layer drawn from two textures is the same picture bit for bit; a
    texture that is all of its layer still uses the hardware's filtering,
    within 2/255 of the texel-by-texel read (measured on three adapters).
  - Coarser levels of detail are built from the content at full
    resolution by 2×2 area averages in linear light, premultiplied, the
    same bytes on both backends, so images inside are filtered over their
    whole footprint; a member in a coarse group-surface tile is prefiltered
    the same way. The reductions are kept between frames (64 MiB per
    layer) and updated incrementally. A tiled group's surface tiles each
    keep their own stamp (perspective included), and glass blurs a tiled
    layer across its tiles, in parts of the pane with gutters as wide as
    the blur reads, in the frame it is drawn. The inputs are cells of a
    grid anchored at the layer's corner, at a level (64 to 512 texels a
    side) chosen by the pane's footprint and by what is kept, with
    hysteresis; they are kept between frames and shared by panes with the
    same blur: a cell is recorded and blurred again only when its
    footprint, the layer's map or the tiles and members under it change.
  - `TextureCache::invalidate_region(rect)`: only that part of a layer's
    content changed; a tiled layer re-draws only the tiles and areas it
    overlaps, and the region reaches every layer around it, grown at each
    resampling composite by three texels of the coarsest level shown there
    and carried through each one's map (translation, scale, rotation,
    perspective: the bounds of the carried region, cut at the eye's plane),
    or "everything" past a map that is not invertible; a tiled group
    records again only the surface tiles the region meets. More than 64
    regions count as the whole.
  - A tiled group accounts for each member's change on its own: a member
    that changed with no region for it (told "everything", a record nobody
    was told of, a move or resize) re-records its whole old and new
    footprint, whatever regions other members report the same frame.
  - `invalidate()` on a tiled layer hashes every redrawn area (128 bits,
    identical on both backends); on wgpu the hash is computed and compared
    in a compute pass, the reductions are gated on the result on the GPU,
    and only a few bytes are read back asynchronously — no frame waits.
  - A member's attachment clip no longer depends on which pass drew its
    parent: overflow is visible, and a member is clipped only by explicit
    clips. A layer's content is drawn for its viewport grown by 1/16 px,
    so the layers iced's `Stack` opens over the viewport it is handed
    clip nothing, while a scrollable exactly the layer's size clips its
    members' overflow (it used to be taken for a `Stack`'s layer).
  - Retained-scene fixes from a review: resting content-stack pages past
    the first show; a member invalidated by its own update shows that
    frame; flattened live layers keep their content; a morph outside its
    clip shows nothing; glass reads a source's members from its first
    frame and drops tiled registrations when the source leaves tiles;
    overflow survives group opacity, flattening and live drawing; `Snap`
    reads alike on both backends; display-list capture keeps enclosing
    layers and transformations; concurrent invalidations are atomic; the
    GPU area hash of an
    sRGB texture hashes its stored bytes; members added to or removed from
    the tree are found without an invalidation; a strategy change starts
    over.
  - Glass over a tiled layer gives the same picture, byte for byte, at
    every cell level, after any history, and as over the layer in one
    texture: inputs are read as windows of the layer's texel grid, and the
    GPU blur chain reads texels with exact weights instead of filtered
    fetches (which also makes its halving the 2×2 box the CPU uses).
  - wgpu: composites in one batch lay their uniform blocks on the device's
    offset alignment (512 bytes at 256), where two or more in one batch
    failed validation.
  - Clips between a layer and its members have no fixed complexity limit:
    a nest of turned clips of any depth intersects to the polygon it is
    (the 16-vertex cap, and the enclosing polygon past it that let more
    through at its corners, are gone), rendered consistently across the
    supported backends within available resources and numerical
    precision. On wgpu a frame's clip edges live in a storage buffer that
    grows as it needs to, or, on a device without storage buffers in the
    fragment stage (WebGL2), in a float texture read texel by texel — the
    same bytes either way. A clip is immutable shared data: cloning a
    composite or retaining a display list shares it, and an unchanged
    clip reuses its allocation frame after frame. No clip clips nothing;
    an empty clip (an intersection with no area) draws nothing.
  - A live layer with members stays live (its list replayed, no texture
    recorded). The renderer no longer hands the backend empty layers: on
    `iced_wgpu` 0.14 the layer merge could move the composites after an
    empty layer into it, cut to its bounds — a member cut to the live
    layer's box, a later sibling not drawn.
  - A group too large for one texture with its members' overflow, and a
    tiled group, draw their surface in tiles covering the members'
    footprints, so overflow shows with the group's opacity applied once;
    it is cut only by explicit clips.
  - `iced_texture_cache::Stack` (`stack`, `stack!`; re-exported by
    `iced_luminate`): iced's `Stack`, its layers opened through the new
    `TextureRenderer::with_stacking_layer` (default: a plain layer). Every
    other layer is a clip: a stock `iced::widget::Stack` inside a layer's
    content now cuts overflowing members at its viewport (it used to be
    taken for a pass-through by its bounds); luminate's lets them overflow.
    The 1/16 px sentinel viewport is gone. Luminate's widgets, examples
    and tests use luminate's stack.
  - Culled member discovery. A layer drawn live, in tiles, or reached for a
    member whose texture is stale used to draw its whole content, out of
    view included, to find its members, and still does by default. A layer
    told its content is trusted (`Layer::culled_discovery(true)`: no hidden
    widget in it draws differently under a larger viewport, every widget
    paints within its layout box), whose content reports how it draws, now
    draws it for a *culled viewport*: the part in view,
    widened by the layout boxes on the way to every member whose
    transformed footprint (its own extent and its members', grown by their
    reach) is in view, cut to the layer's box. A clip opened under it cuts
    members exactly as in a full traversal, never by the narrower culled
    viewport. Every culled pass is checked as it runs (members joining as
    predicted, in order, at the predicted translation, with no clip of
    unknown provenance between; viewports handed down as predicted);
    otherwise the pass is discarded whole, pixels included (a pass drawn on
    screen is captured and shown only if sound), and the content is drawn
    in full. Report generations enter the walk's ordered hash one by one,
    so changes that cancel in a sum still refresh discovery. Measured: a 2 000 px live
    list in a 100 px scrollable prepares 3 rows of text on its first
    frame instead of 40; tiled, the pass that finds members generates 3
    of 40 canvases (the tiles in view still record whole tiles). A member
    laid out far from where its transform shows it widens the pass by
    every row between: up to the cost of a full traversal. Layers in or
    making a 3D context, and layers a pane of glass reads (or inside one),
    always traverse in full. See `docs/design/3d-transforms.md`.
  - Luminate's own containers, which report how they draw:
    `iced_texture_cache::{Column, Row, Grid, keyed::Column, Container,
    Button, Scrollable}` (`column`, `row`, `grid`, `keyed::column`,
    `container`, `button`, `scrollable`; `column!`, `row!`; re-exported by
    `iced_luminate`), adapted from `iced_widget` 0.14 with iced's API and
    iced's style types (`Catalog`, `Style`, `Status`, …, re-exported), and
    their own `scrollable::{Direction, Scrollbar, Anchor, Viewport}` (iced's
    keep their fields private). Every stock iced container still works
    inside a layer and falls back to a full traversal. Luminate's widgets,
    examples and tests use luminate's containers; `FadingScrollable`
    wraps luminate's `Scrollable` and needs a `TextureRenderer`.
  - `iced_texture_cache::Stack` reports how it draws; its clip, when asked
    to clip, cuts members by the viewport of a full traversal.
  - `TextureRenderer::raw_clips_since` (default `true`: provenance unknown)
    and `TextureRenderer::with_reported_layer` (default a plain layer).
  - `Layer` reports itself through `Operation::custom` and traverses its
    content in `operate` (other operations see it as any container).
  - A layer its container culls (past the layer around's box) asks to be
    reached once, not every frame: it no longer makes the layer around redraw
    its content, and a live member there re-record, on every frame at rest.
  - Textures no way of drawing uses are freed: the store notes when each
    texture was last recorded, composited or read, and frees one a layer
    marked evictable (`TextureRenderer::set_evictable`, default a no-op)
    once a whole frame passes without such a use — a live or tiled layer's
    own texture, a surface, surface tiles — drawn or not. The handle, the
    application's own included, stays valid and records again when next
    needed. Tiles of a layer tiled no more, prefiltered levels and glass
    inputs unused for a frame are dropped too. A window back in an earlier
    state holds the same textures as a fresh one.
  - Glass over a layer whose flattened picture with its members' overflow
    is too large for one texture reads it in parts, overflow included, as
    over a tiled layer; glass over a context at rest reads its planes as
    drawn, not as a planning pass collected them.
  - Retained-scene fixes from a second review: a preserve-3d member's
    overflow shows under its parent's group opacity (its bounds were taken
    for "unknown" and dropped); a flattened plane too large for one texture
    with its overflow is drawn in surface tiles instead of cut to its own
    extent; an explicit clip larger than the viewport clips (only a layer
    whose bounds equal the sentinel viewport passes through); an offscreen
    live layer still draws its members that are in view; glass no longer
    reads a context's planes, or a tiled or flattened registration, after
    the layer stopped being drawn that way; `Element::new(content_stack(..))`
    is the same widget as `.into()`; a clip with no area is empty; removed
    3D contexts let their textures go whether or not glass read them, and a
    layer lets go of its surface and surface tiles a frame after it stops
    using them; clips are held only by what carries them (no global table:
    a long animation with unique clips keeps no more than are alive); glass
    over a context at rest records and blurs nothing again.
  - Retained-scene fixes found by a differential test (retained frames
    against fresh builds, both backends): glass over a layer registered
    from inside a recording maps it through where that recording is
    placed; the planes of a 3D context note their placement, so glass
    does not read a 2D placement of an earlier frame; a tiled layer's
    plan reads its tiles at their current extent after a resize; a tiled
    group's surface tiles start over with its tiles.
  - Retained-scene fixes from a third review: glass over a 3D context that
    is drawn in several parts (a group surface in tiles) reads every part
    the pane overlaps, each carried by its own map and cut to the region it
    shows, in compositing order (it read the one part meeting the pane
    most); a flattened live layer whose surface is unchanged no longer
    records its own texture again every frame (it is recorded only when
    the surface is).
  - On wgpu a raster image is loaded before it is drawn: a layer recorded
    in the frame an image first appears no longer keeps it blank (iced
    uploads a large raster on a later frame otherwise).
  - `ContentStack` pages are live at rest, like a pager's, and a slide is
    a translation the scene carries the page by: sliding re-composites
    without visiting the widget tree.
- `iced_texture_cache::TextureRenderer` gains required methods:
  `with_primitives`, `note_flattened`, `transformation`, `clip_depth`,
  `clip_since`, `capture`, `replay`, `draw_context`, `fits`, `reduce`
  (with a `gate`), `hash_area`, `note_window` and `note_placed`. A third-party
  implementor must add them.
- Licensed the workspace under LGPL 2.1 or later. The bundled Inter font
  remains under the SIL Open Font License 1.1.
- `iced_texture_cache::Composite` is `Clone` but no longer `Copy`: it may
  carry a clip of any number of vertices, shared between its clones
  (`Arc`). Code that copied a composite implicitly clones it instead.
- `iced_texture_cache::Composite` is `#[non_exhaustive]` and carries the
  composite's map as a new `transform: Transform` field; build it with
  `Composite::new(filter)` and the setters `transform`, `opacity`, `filter`,
  `corners`, `warp`. `TextureRenderer::draw_cached` lost its
  `transform: Transformation` argument, which now travels in the composite,
  and draws any 2D affine map on both backends (one path per backend, no
  separate affine method). A third-party `TextureRenderer` must draw the new
  field.
- `iced_texture_cache::TextureRenderer::draw_frosted` takes the pane's
  placement as a `Transform` instead of a `Transformation`. A pane reads its
  source through the inverse of the full map the source was composited
  under, so glass over a rotated, skewed or mirrored `Cached` shows it as
  drawn rather than upright, and the pane itself may be turned or skewed,
  its edges and corners cut in its own frame. The software backend now
  resamples the blurred backdrop at the GPU's exact positions instead of
  stretching a whole-texel crop into place, so the two backends no longer
  disagree by up to a derived texel.
- `iced_texture_cache`: the software backend resamples every composite on
  the CPU (`resample.rs`) with the wgpu shader's arithmetic and hands
  `iced_tiny_skia` a raster aligned with the device grid, instead of drawing
  the texture through its image pipeline. `FilterQuality::CatmullRom` is
  therefore a true Catmull-Rom on the software backend too, where it used to
  degrade to bilinear, and the two backends agree to within a few levels per
  channel on sub-pixel, rotated and rounded composites.
- `iced_texture_cache`: `Cached::scale` scales about the new
  `transform_origin` (the centre, as before, unless it is set), and a
  negative scale mirrors instead of being unsupported.
- `iced_animate`: `Anim<T>` no longer requires `T: Animatable` to be read.
  `constant`, `get`, `target`, `map`, `is_animating`, `is_live`,
  `mark_tier` and `tier` take any `T: Clone + 'static`, and `map` may
  project into any such type, so a progress can drive a structured value;
  `From<&Anim<T>>` likewise, so a setter accepts `&handle` of a
  `TransformList` as it accepts a clone.
- `iced_animate` depends on `arc-swap` (MIT OR Apache-2.0) for the
  lock-free shared ends of `Motion::transition`.
- `iced_animate::Animatable` takes slices: `write(self, out: &mut [f32])`
  and `read(src: &[f32]) -> Self`, and `COMPONENTS` has no cap. Every
  value is one engine track — one timeline, phase and repeat cycle, a
  spring and velocity per component — stored inline up to
  `INLINE_COMPONENTS` (4) and on the heap beyond. `MAX_COMPONENTS` is gone
  (see **Removed**).
- `iced_animate::transform::TransformOrigin` gains a depth, `z` (CSS's
  third `transform-origin` value), set with the `z(f32)` setter; it is now
  five components and still animates component by component.
- `iced_animate::transform::TransformList` is the authored value only:
  `to_affine(Size)` and `TransformFunction::to_affine(Size)` return
  `Option<Affine>` — `Some` only when the list is exactly a 2D map, never
  dropping depth or perspective — beside the new, always exact
  `to_matrix(Size) -> Matrix3d`; `functions()` returns `&[TransformFunction]`
  (a blended remainder is now a `matrix`/`matrix3d` function, not a hidden
  item). It no longer implements `Interpolate`: interpolate with
  `interpolate_at(&to, t, reference: Size)`, which resolves a remainder that
  must blend as a matrix against an explicit box, and animate with
  `Motion::transform` (see **Added**).
- `iced_texture_cache::Cached::transform` takes `impl Into<Anim<TransformPose>>`
  (a `TransformList` still converts) and resolves it against the layout box
  every frame. 3D lists are accepted and drawn on both backends: the box's
  plane is flattened into the space it is laid out in, sampled
  perspective-correctly, cut where it passes behind the eye, and hit-tested
  through perspective.
- `iced_texture_cache`: the composite shader's `Params` are 240 bytes (a
  projective row for the projection and the mask, and the primitive's device
  size); a third-party copy of the shader must follow. Frosted glass reads a
  source through the homography it was last drawn under.
- `iced_animate::transform::Transform` may hold a 3D matrix: `to_affine` is
  `None` for one (lossless), `map_point`, `bounds_of`, `to_local` and `hits`
  work through perspective.
- `iced_animate::transform::Offset` is defined in the new `iced_animate::values`
  module (still re-exported from `transform`).
- **Breaking:** transforms take CSS's value types (`iced_animate::values`).
  - `TransformOrigin { x, y, z }` is `LengthPercentage`, `LengthPercentage`,
    `Length` (was `Offset`, `Offset`, `f32`): `min()`, `max()` and
    `clamp()` are kept and resolved against the current box, and the depth
    takes no percentage by its type. It is no longer `Copy` nor
    `Animatable`: `Motion::to` animates it leaf by leaf (structured
    springs, see Added), each number keeping its velocity as before.
    `TransformOrigin::new(x, y)` takes `impl Into<LengthPercentage>` and
    `z(…)` an `impl Into<Length>` (an `f32` or an `Offset` still converts);
    `resolve` takes `&self`.
  - `TransformFunction::{Translate, TranslateX, TranslateY, Translate3d}`
    hold `LengthPercentage`s; `TranslateZ`, `Translate3d`'s depth and
    `Perspective` hold `Length`s. `TransformFunction` is no longer `Copy`;
    its methods take `&self`. The `TransformList` builders take
    `impl Into<LengthPercentage>` / `impl Into<Length>`, so existing calls
    with `f32` or `Offset` compile unchanged.
  - `Motion::to` takes any `iced_animate::Target` (every `Animatable`, and
    the structured values) and returns `Anim<T::Output>`.
- `iced_texture_cache::gradient(…)` takes `impl Into<Anim<GradientMix>>` (a
  `Gradient`, a cross-fade, or a handle on either; an `Anim<Gradient>`
  converts), and `GradientPaint::resolved` is `None` for a cross-fade.

### Removed

- **Breaking:** the `Composite::filter(quality)` builder, deprecated during
  item 4. Use `Composite::quality(quality)`, which it called.
- **Breaking:** `Frosted::downscale` and the `Frost::downscale` field. Since
  item 4 they changed nothing: the shared kernel chooses its own reduction
  from the error bound it must meet and keeps the derivative at the source's
  resolution. Drop the call (`frosted(page).radius(12.0).downscale(4)`
  becomes `frosted(page).radius(12.0)`) and the field from `Frost { .. }`
  literals.
- The former glass blur chain (the crate-private `blur` module and
  `shader/blur.wgsl`): glass runs on the shared filter kernel (see
  Changed).
- `iced_texture_cache::{Radial, RadialGradient, radial_gradient, RadialRenderer,
  RadialCache}`: replaced by the general `Gradient` paint (see Added). To
  migrate:
  - `Radial::new().center([cx, cy]).radii([rx, ry]).add_stop(o, c)` becomes
    `Gradient::radial(RadialShape::ellipse(EllipseSize::Radii(fraction(rx),
    fraction(ry))).with_center(Position::new(fraction(cx), fraction(cy))))
    .stop_at(c, LineOffset::fraction(o))`. Here `fraction` is
    `LengthPercentage::fraction`; ellipse percentages are per axis, as the
    old fractions were.
  - `radial_gradient(fill)` becomes `gradient(fill)`. `RadialRenderer`
    implementors implement `GradientRenderer::draw_gradient`.
  - Animated `center`/`radii` become an animated gradient (`Anim<Gradient>`).
  - Behaviour changes:
    - equal offsets are a hard stop rather than a replacement;
    - offsets outside 0..1 are honoured;
    - there is no limit of eight stops;
    - colours are not clamped;
    - interpolation is explicit (iced colours default to sRGB, as CSS's
      legacy colours do);
    - edges are anti-aliased on both backends;
    - large fills are drawn in strips and never vanish.

- `iced_texture_cache::Composite::plain`: use `Composite::new`.
- `iced_animate::MAX_COMPONENTS`: an `Animatable` may have any number of
  components; `INLINE_COMPONENTS` is how many a track stores inline.
- `Interpolate for TransformList`: use `TransformList::interpolate_at` and
  `Motion::transform`.

### Added

- `iced_luminate::widget` is the canonical widget namespace. Luminate's
  reporting containers under iced's names, with iced's constructor, type
  and module paths: `column`/`Column`/`column!`, `row`/`Row`/`row!`,
  `grid`/`Grid`, `keyed::column`/`keyed::Column` (also `keyed_column`),
  `container`/`Container` with iced's alignment helpers (`center`,
  `center_x`, `center_y`, `right`, `right_center`, `bottom`,
  `bottom_center`, `bottom_right`, built on luminate's container),
  `button`/`Button`, `scrollable`/`Scrollable`, `stack`/`Stack`/`stack!`;
  `widget::button::Style`, `widget::scrollable::Direction` and the like.
  Their types default to Luminate's `Theme` and `Renderer`; any theme
  implementing iced's Catalogs and any renderer implementing
  `TextureRenderer` still work. The macros expand through `$crate` only
  (no `iced_texture_cache` dependency or import needed, renamed
  dependencies work). Other iced widgets are re-exported by name (`text`,
  `checkbox`, `slider`, `tooltip`, `pane_grid`, `mouse_area`, … and, behind
  `image`/`canvas`, `image`/`canvas`), never by wildcard; iced's
  `progress_bar` and `table` are not, since Luminate's own take those
  names. Layers and compositing are in `widget::compositing` (`layer`,
  `Layer`, `cached`, `frosted`, `pager`, `content_stack`, `report`, …).
  Importing the namespace does not change widgets built elsewhere (an
  `iced::widget::column` stays iced's and makes a layer traverse in full).
  The root re-exports (`iced_luminate::{column, Column, …}`) remain.
- `iced_texture_cache::{center, center_x, center_y, right, right_center,
  bottom, bottom_center, bottom_right}`: iced's alignment helpers on the
  reporting container.
- `Layer::culled_discovery(bool)`: opt-in culled member discovery (see
  **Changed**).
- `iced_texture_cache::report`: the reporting contract a container meets for
  a layer to draw its content culled — `DrawReport`, `ChildReport` (per
  child: `culled_by`, `narrowed_to`, `narrowed_or_kept`, `clipped_to`,
  `translated_by`; a `generation` as the explicit invalidation hook), the
  `DrawReporting` trait reached through `report::operate` (which
  announces the report through `Operation::custom`), the drawing helpers
  `report::hand`, `report::clip` and `report::clip_to_viewport`, and the
  `Reported` wrapper (`reported(content)`: `.clip(bool)`, `.translate(v)`,
  `.forwards_unchanged()`, `.generation(n)`) which does what it reports.
  A missing report means a full traversal. A wrapper hidden from every
  walk (forwarding its tree, layout, `operate` and drawing to its content)
  cannot be detected by any check in iced's widget interface, so culling
  is opt-in per layer: `Layer::culled_discovery(true)` states that the
  content holds no such wrapper whose drawing depends on the viewport
  (beyond skipping what lies outside it). Without it a layer traverses its
  content in full.
- `iced_texture_cache::testing::{DiscoveryCounts, discovery_counts,
  reset_discovery_counts, cull_members}` (diagnostics; the counts tell
  texture records and layers wholly in view apart from full passes).
- `iced_texture_cache::scrollable::Scrollbar` is read through getters
  (`width()`, `margin()`, `scroller_width()`, `anchor()`, `spacing()`) and
  built through `with_*` builders (`with_width(..)`, `with_margin(..)`,
  `with_scroller_width(..)`, `with_anchor(..)`, `with_spacing(..)`), its
  fields private; this replaces iced's builder names (`width(..)` and so
  on) for luminate's `Scrollbar` only. `scrollable::Anchor` converts to and
  from iced's.
- `iced_texture_cache::testing::holds_texture` (diagnostics): whether the
  store holds one cache's texture. `testing::simulate_max_texture_size(Some(n))`
  (diagnostics) simulates a device limit on both backends: `fits` says no
  past `n` texels a side and `record` refuses
  (`Record::Uncacheable`); `force_tiles` still only forces the tiled path. `testing::derived_textures` (diagnostics): how
  many derived textures (prefiltered levels, glass inputs, tiles) a tiled
  layer keeps handles to, and how many the store holds.
- `TextureRenderer::holds` (provided; default `true`): whether the store
  still holds a cache's texture, so that a handle whose evictable texture
  was freed records again before it is read.
- Dropped members, exactly: a member a culled pass no longer reaches has its
  textures — prefiltered levels, glass inputs and tiles included, which it
  used to drop at once — made evictable, and each is freed at the first
  frame boundary ending a frame throughout which nothing used it; dropping
  never erases a use earlier in the frame. Selection goes by where a member
  shows now: a member's attachment noted from a pass replaces what was
  noted from where it was attached before (a scroll no longer keeps it one
  frame longer), and a member moved into or out of view by its own
  transform, standing still, finds the members again that frame. See
  `TextureCache`'s *Memory*. Luminate's scrollable
  answers iced's `scroll_to`, `snap_to` and `scroll_by` operations by `Id`,
  and reports the same viewports as iced's on the same input.
- 2D affine transforms on composites, the CSS way, on both backends; see
  the two crate sections below and `docs/design/affine-transforms.md`.
- 3D transform arithmetic, the CSS way (CSS Transforms 2), backend-free in
  `iced_animate::transform`; see `docs/design/3d-transforms.md`:
  `Matrix3d` (`matrix3d()`, `with_translation`, `with_scale`,
  `with_rotation_x/_y/_z`, `with_rotation` (`rotate3d`), `with_perspective`,
  `then`, `around`, `inverse` in `f64`, `is_2d`, `to_affine`, `flatten`,
  `flattened`, `is_backface_visible`, `decompose`); `Homography`, a box's
  plane as drawn (`map_point` with points behind the eye having no image,
  `inverse`, `jacobian_at`, `clip_quad` — the §4.2 cut at the eye's plane —
  `bounds_of`, `to_local`, `hits`, `affine_approximation` with a rigorous
  error bound covering `f32` cancellation), `normalised` (a homography
  scaled so its `w` row is at most one, which `Matrix3d::flatten` returns);
  `Decomposed3d` and `Quaternion` (§13: unmatrix, CSS's slerp
  as written, numerically robust, and a separately named
  `slerp_shortest`, the explicit choice for the short path; both normalise
  their ends, so rounded quaternions and `q` against `−q` blend as
  rotations, and CSS's slerp keeps the specified arc with no cut-off — two
  nearly equal half turns are joined the long way, a whole turn, as §13.1
  prescribes; three documented deviations from the
  §13.1 pseudocode
  where it fails to round-trip: the rotation matrix's reading, a skew
  applied twice, and the signs of an exact half turn); the 3D
  `TransformFunction`s and their `TransformList`
  setters (`translate_z`, `translate_3d`, `scale_z`, `scale_3d`,
  `rotate_x`, `rotate_y`, `rotate_z`, `rotate_3d`, `perspective`,
  `matrix_3d`) interpolated by §14's rules; `TransformPose` and
  `Motion::transform` / `Motion::transform_in`, transform transitions
  resolved against an explicit reference box, whose interruption starts
  from the resolved pose and discards the history before it; and
  `transform::scene` (`Plane` with `is_shown` and `draws`, `order`,
  `front_most`, `Fragment` with `contains`, `THINNEST`, `Edge`,
  `BackfaceVisibility`, `TransformStyle`): a 3D rendering context's exact,
  intersection-aware drawing order and its hit test, which is that order's
  answer by construction. `order` and `front_most` take the device scale
  factor. A plane that cannot draw — a hidden back facing the viewer,
  wholly behind the eye, past `f32` on screen, or thinner than 1/64 of a
  device pixel (of no size, or seen edge on) — never enters the ordering,
  as content or as a cut through other planes, and is never hit; every
  piece of a plane that draws is kept, however thin, so the pieces tile it
  exactly. The hit test passes over a fragment whose plane cannot invert
  the point.
- `Homography::{near_cut, is_in_front}`: the one near-plane condition.
  Clipping, bounds, `to_local`, the `Cached` pointer and both renderers'
  samplers all cut at it, judged on the screen's side, so under
  perspective a pixel is drawn exactly when the hit test finds a point
  under it (previously the renderers drew the whole rectangle round the
  clipped quad, and the pointer ignored the cut).
- `iced_animate::Motion`: a key reused with a value of another type, or
  with another meaning — across a transition and a plain track, or across
  transitions of different end types (`transition` of one `Interpolate`
  type and another, `transition` and `transform`) — is reported (debug
  assertion, error log) and, in release, given a fresh track, by one check
  and one code path for every mismatch; `get` of the other type returns
  `None`; nothing is mutated before the check, so no later frame can find
  a track holding a value that does not fit it, and a handle on the old
  track never observes a value of the new meaning.
- CSS gradients (`docs/design/gradient.md`):
  - `iced_animate::gradient` holds the backend-free value and arithmetic.
    - `Gradient`: linear (angles, sides, corners), radial (circle or
      ellipse, extents including Images 4's two-value form, explicit sizes,
      CSS's degenerate rules), conic, and repeating forms.
    - Stops, two-position stops and transition hints, with CSS's fix-up.
    - `StopColor`: any CSS Color 4 space, with missing components and
      parse-time clamping.
    - `Interpolation`: every CSS `<color-interpolation-method>`, with the
      legacy-sRGB default.
    - Ray Trace gamut mapping.
    - `Resolved::pixel`, the box-filtered colour of a pixel's footprint.
    - `paint`: coverage, dithering and quantisation.
  - `iced_texture_cache::{gradient, GradientLayer, GradientPaint,
    GradientRenderer, GradientCache, Corners}`: the paint on both backends,
    one shared arithmetic (a per-pixel software raster and a mirroring
    WGSL shader, with a WebGL2 texture fallback for its segment store).
    Elliptical corners, a gradient box, deterministic dithering, and
    region-only invalidation of enclosing layers.
  - A **Gradients** page in the Luminate overview.
  - Gradients animate (CSS Images 4 §7.4) under any curve:
    `Motion::to(key, curve, gradient)`, and `Motion::gradient` with a
    gradient box, a stop-colour space and the timing of discrete changes
    (`GradientAnimation`, `StopAnimation`, `Discrete`). Corresponding
    gradients move leaf by leaf; repeating ones meet in their common cycle;
    the rest cross-fade (`GradientMix`), each term's weight a spring whose
    rendered value is clamped, with continuity when retargeted while
    clipped and at most 8 terms (older ones frozen into a `Snapshot`,
    rasterised once, `Rgba16Float` on the GPU). See the design note's
    Animation section.
  - A gradient whose segments a frame's GPU store cannot hold is drawn from
    the CPU's raster (never nothing), and a fill removed from a layer's
    content invalidates its own region of that layer without the
    application's help.
- Gradient robustness (review findings 1–8): a fill tells its layer where
  it painted in that layer's own space (scrolls and transformations
  between included; `GradientRenderer::to_layer`, a provided method whose
  default, `None`, invalidates whole); the GPU's CPU fallback rasterises only what shows, in
  tiles, and never draws on stale parameters; snapshots keep the device's
  resolution at any size (lazily rasterised tiles; the 2 048-texel cap is
  gone); a changed curve alone retargets structured values and
  transitions; converting a gradient for animation changes nothing drawn
  (CSS's fix-up order, authored parts kept at rest); keyword directions
  never accumulate turns; steep hints are filtered from whole-segment
  moments and graded quadrature (CPU and shader); weights normalise in
  `f64` (`gradient::motion::normalise`), and extreme finite inputs never
  reach quantisation as NaN or infinity. Shaders decide finiteness by bit
  pattern (WGSL guarantees no comparison with an infinity or a NaN, nor
  any result of an overflow), and gradient geometry past 10¹⁸ is drawn
  from the CPU's raster on `wgpu`. Snapshot tiles unused for a frame are
  freed at the frame boundary, as textures are, and rasterised again on
  demand.
- Gradient robustness (review round 3): a snapshot whose sampled texels
  exceed the device's texture limit (a box shrunk far below the size it
  froze at) is drawn from the CPU's raster instead of failing validation
  (`testing::simulate_gradient_snapshot_side`); a fill removed the frame
  after it moved invalidates where it was last drawn, not where it was the
  frame before; retired `min()`/`max()`/`clamp()` nodes inside an animated
  gradient's geometry, stops and hints are pruned once at rest; hints
  copied into a repeating gradient's common cycle, and size keywords
  converted once the box is known, keep their motion; huge footprints no
  longer underflow the filter's trapezoid weights to zero (an opaque
  gradient turned transparent at a Jacobian of 10²³), and a footprint far
  wider than a radial line takes the pad's colour.
- Gradient robustness (review round 4): the filter integrates the decoded
  colour accurately (stop pairs cut where colour conversion turns sharply:
  an HSL hue turn was 14 steps off), integrates conic and radial centres
  over the angles and radii the footprint actually covers (a stretched
  footprint at a conic centre took the turn's average), and keeps a
  footprint's width far along a line (an opaque gradient went transparent
  10⁷ px along). `Segment` gains `origin` (`SEGMENT_LEN` is 8), `Field`
  gains `t_offset` and `gradient_offset`. Copies made for a repeating
  gradient's common cycle carry the motion of `min()`/`max()`/`clamp()`
  positions — coefficients and operands — as well as affine ones; snapshot
  grids are at most 2³¹ texels a side and their tile arithmetic cannot
  overflow.
- Representable gradient animation state (review round 4, P2): expanding
  a repeating gradient to its common cycle no longer corrupts positions
  past `f32` (stops at ±`f32::MAX` retargeted from two stops to three
  published `[-MAX, MAX, 0, 0, 0, 0]`). Every number the state is built
  from — period, copies, midpoints, their velocities, `LengthPercentage`
  arithmetic and blends — is formed in `f64` and rounded once; a cycle
  still not representable (a position or velocity past `f32`) cross-fades
  instead, as a period past `f32` draws without repeating. A gradient
  whose stop colour is past `f32` in its leaf space is held whole (shown
  as authored, cross-fading), a size keyword whose radii are past `f32`
  stays a keyword, and a weight rebased onto a near-zero total keeps a
  finite velocity. Nothing is published before it is checked.
- Gradient coordinate overflow and raster bounds (review round 5, findings
  2 and 3): the dither's anchor is the gradient box origin's phase in the
  64-pixel noise period, exact for any finite origin (a box starting at
  −3·10⁹ px panicked with a subtraction overflow in debug), and
  `paint::noise` is periodic over every `i32`. A paint drawn directly,
  outside any texture recording, is rasterised only within the viewport
  the renderer was last reset to (a 6·10⁹ px wide fill in a 4×2 viewport
  overflowed, and a 4 096×64 fill computed all 262 144 of its pixels to
  show 8);
  the `wgpu` path places its primitive through the same bounds, and pixel
  spans are measured in `i64` (`gradient::logical` overflowed on the `wgpu`
  path). `testing::gradient_raster_pixels` counts the CPU raster's work.
- Raster work bounded by the drawing target, without dropping pixels
  (review round 5): a renderer never reset and not recording has no
  target, so its first raster — a gradient on either backend; on the
  software backend also a composite, pane of glass or 3D context — defers
  itself and the rest of the frame (as a display list) to the present or
  screenshot, which replays it bounded by the target (a 4 096×64 fill
  drawn into a never-reset renderer computed all 262 144 pixels to show 8;
  a 6·10⁹ px one did not finish). What cannot wait (a canvas's geometry or
  an editor drawn after it) makes such a raster an explicit error
  (`log::error!`, `testing::unbounded_rasters`) that draws nothing —
  never a crop. The software composite, glass and 3D context rasterise
  only what the target shows: a 4×4 texture composited 40 000 px a side
  was refused past the 16 384 px software limit and drew nothing.
- Deferred drawing at the target's scale (review round 6): the present
  and the screenshot adopt the target's scale factor before replaying
  what waited for it, not after, so a fresh renderer's deferred rasters
  are drawn at that scale (a 4 px ramp read back at 2× drew
  `[32, 32, 96, 96, …]`, each 1× pixel duplicated, for
  `[16, 48, 80, 112, …]`; at 1.5× a composite of 1-device-pixel columns
  drew blended pairs). Gradients on both backends, and the software
  composite, pane of glass and 3D context, at 1×, 1.5× and 2×, draw as a
  reset renderer draws them directly.
- A fresh `wgpu` renderer's rasters at the target's scale (review round
  7): a renderer never reset and not recording now defers its `wgpu`
  composites, panes of glass and 3D contexts to the present or
  screenshot as it deferred gradients and the software rasters, so they
  are placed at the scale the frame is presented at (they drew at 1×
  whatever the target: at 2× a composite of 1-device-pixel columns drew
  at half size).
- Canvas geometry and text editors wait with deferred drawing (review
  round 7): drawn after a raster that waits for the target, they are held
  (the geometry moved in, the editor by the weak reference the backends
  keep themselves) and drawn in their place at the present. They forced
  the deferred raster out unbounded instead, an error that drew nothing.
  `testing::unbounded_rasters` now counts only a present at a scale that
  is not positive and finite.
- Frames drawn for their target, versions kept for their draws (review
  round 8). `TextureRenderer::begin_frame(FrameTarget)` begins a frame
  for a target — physical size and scale factor, validated by
  `FrameTarget::new` — adopting its scale before anything is drawn, and
  `screenshot_frame` captures it or returns a `FrameError`; both are
  required trait methods. A frame is shown only at the scale it was drawn
  at: a window's frame drawn before a scale change (iced gives the
  renderer the scale only at the present) is not presented — the scale is
  adopted, the present reports `SurfaceError::Outdated`, and `iced_winit`
  redraws at once at it (pinned by `tests/iced_redraw.rs`) — so no frame
  is presented at a scale it was not drawn for, though the previous frame
  stays up until the redraw; `Headless::screenshot` and window
  screenshots of such a frame are empty, never the wrong image
  (`testing::frame_mismatches`). Deferred drawing is gone: it read a
  texture at the present, after later records in the frame had changed
  it. A renderer neither reset nor begun draws no raster (an explicit
  error, `testing::unbounded_rasters`). On `wgpu`, a cache recorded again
  at the same size after a draw of it in the same frame overwrote what
  that draw showed (the record is submitted at once, the draw at the
  present: the first of two draws showed the second version); it now
  records into a new texture, the old one kept until the frame's draws
  are gone (`testing::retained_versions`). Each frame's drawing publishes
  its renderer's own scale to `iced_animate`; `DeviceGrid` now makes that
  renderer-owned value available directly to animated layout (the global
  publication remains the compatibility fallback).
- The software size cap is an error (review round 7): a composite, pane
  of glass or 3D context whose visible part exceeds 16 384 px or 256 MiB
  is logged at `error` (was `warn`), as it draws nothing, and counted
  (`testing::oversized_rasters`).
- `wgpu` composites cut to the target (review round 7): the composite,
  glass and 3D context primitives cover only what the target shows, as
  the software rasters do. A 4×4 texture composited 40 000 px a side over
  an 8×8 target failed wgpu validation (`set_viewport` of 40 000×40 000
  past the 8 192 limit); it now draws the CPU's pixels through an 8 px
  primitive (`testing::take_widest_primitive`).
- Linear gradients measured from their first stop (round 7, decision 2):
  a linear field's origin (`Field::origin`, `Field::Linear { origin,
  direction }`, was `{ start, direction }`) is the point of its line at
  its first stop, rounded to `f32`, and every `t` of a resolved linear
  gradient — `Field::t`, `Resolved::sample`, `Segment` positions, the
  period's start — is measured from it, so `t` is CSS's position on the
  line less the first stop's (`Resolved::origin_t`, new, is the
  difference; a point before the first stop has a negative `t`). Stops
  10⁶ to 10⁹ along the line now draw exactly as at its start, on both
  backends: one-unit ramps 10⁹ along (placed by the fix-up, in `f64`,
  between two stops 64 units apart) drew as a few colours, one-unit
  hard stripes and soft colours 10⁷ along differed in 100 to 7 613
  pixels of a 120×90 view. A repeating linear gradient's origin moves by whole
  periods to the one nearest the painted area (`Resolved::origin_near`,
  new, placed in `f64`; a snapshot's texels likewise), so its stripes
  2³¹ to 2³⁶ units from the first stop keep their phase (700 to 8 991
  pixels differed). The filter-accuracy property's "stops far along the line"
  class now reaches 10⁹ (16.3 steps from the line's start, 0.008 now);
  `far_content.rs` checks the same on screen. A repeating gradient
  whose period is tiny beside its distance from the line's start, but not
  beside its stops' spacing, now repeats instead of drawing its average.
  Remaining: detail far from the first stop itself (a first stop at or
  before the line's start, detail 10⁹ past it) resolves as before
  (`docs/design/gradient.md`, "Far from the origin").
- A distant stop costs nearby stops no precision (review round 8): a
  resolved gradient keeps every stop, hint, segment bound and period in
  `f64` (each stop pair cut and integrated in its own frame), and
  `Resolved::measured_from` (new; replaces round 7's
  `Resolved::origin_near`) re-measures a linear gradient from any point,
  subtracting in `f64` before narrowing to `f32` — positions, hints,
  segment bounds, the period's start (its phase moved by whole periods
  in `f64`); the moment tree is built from `f64` positions and shared.
  The renderers measure from a whole device pixel near what they draw:
  the software path from the centre of each 256-pixel square (anchored to
  the gradient box, so scrolling by whole pixels and splitting a raster
  change no byte), the GPU from one per draw (the gradient now packed per
  draw), a snapshot from each tile's centre. `linear-gradient(red -1e9px,
  blue 0, green 100px)` drew green at 128 (blue and green 10⁹ from the
  first stop, rounded to multiples of 64; up to 8 991 pixels of a 120×90
  view differed for stops 10⁶ to 10¹⁸ away), and an animation
  moving the red stop re-rounded them every frame; both now draw as
  without the red stop, on both backends. The quadrature of a part of a
  stop pair takes the pair's ends from the integration interval, not
  `origin + length` (rounded at the scale of the pair's start: near the
  end of a pair 10⁹ long it dropped up to 64 units of footprint, half a
  pixel's colour), and a hint's steep end is found by the piece's offset
  from the pair's start (`filter.rs` and the shader alike). New tests:
  the regression still and animated, and origin independence under
  scrolling, clip changes, layer tile splits and a moved origin
  (`far_content.rs`, `gradient/tests.rs` in both crates); the
  filter-accuracy property gains a distant-stop class (0.010 of a step).
  Remaining: a radial or conic gradient is still measured from its
  centre (`docs/design/gradient.md`, "Far from the origin").
- An easing that returns `NaN` holds the value shown, as intended and
  documented (round 7, decision 1; `CurveKind::Ease`, `Curve::ease`):
  the value the run started from on its first frame, else the last one
  published, until the easing is a number again; the run still ends
  exactly on its target. Tested on scalar tracks (mid-run, from the
  start, after a retarget mid-flight, on an alternating repeat's way
  back) and through a gradient animation.
- Off-screen overflow to the left or the top never changes a heavily
  minified group (round 7, item 7): every pyramid level's texels of a
  group surface are anchored to the layer's corner, not to where the
  surface starts (`Picture::grown_from`; each surface tile's texture and
  the rectangle the compositor reads its texel grid from have their near
  edges moved out to their level's grid, by less than one of its
  texels), so views minified 32 to 8 192 times (levels 5 to 13; a scale
  below `1e-4` hides a layer by design) keep their pixels however far a
  member reaches out — tile keys, boundaries and counts unchanged. The
  level a view of a group surface gets is no longer capped by the
  surface's grid, so by how far its members reached (a surface 43 tiles
  wide drew a view needing level 7 at level 6, one reaching farther at
  level 7): a surface's quadtree starts at `MAX_TILE_LEVEL`. And a
  surface's grown extent keeps its edges in `f64`: a member 6·10²³ units
  to the left rounded the right edge to 0 and cut what was in view from
  the surface's window.
  `far_content.rs`'s property covers it on both backends (24 more cases;
  before, 20 differed on the software backend and 21 on `wgpu`, by 52 to
  2 080 pixels of 10 800).
- A minified group looks the same from one texture or in tiles (round 8):
  it is drawn in surface tiles, prefiltered level by level, wherever the
  tiles it would show are coarser than full resolution, whatever its
  overflow (`node::surface_minified`). Before, a group whose overflow fit
  one texture was minified from that texture read at full resolution
  (aliasing), and the same group with a member far off screen was drawn
  prefiltered: they differed by 272 to 1 012 pixels of 10 800 from a
  scale of 0.35 down to a sixteenth, and on every minified frame of a
  scale animation. One texture now only ever holds a group drawn at full
  resolution. The same for a group flattened in a 3D context, for a layer
  with no members (prefiltered whenever minified, not only inside a coarse
  surface tile), and for a layer too large for one texture (its tiles'
  quadtree starts at the coarsest level its view needs, where it stopped at
  its grid's coarsest level and aliased; a single texture's level is the
  finest any visible point needs, and full resolution where the view
  reaches the eye's plane). One texture and tiles agree up to level 4;
  past it they differ (`docs/known-issues.md`). `tests/overflow_cut.rs`
  and `far_content.rs` (both backends).
- The backends sample Catmull-Rom alike (round 8): the software backend
  clamps its taps to the layer's grid as `wgpu` does (it read a tile's
  gutter past the grid), and both hold a sample to a premultiplied colour
  before its coverage scales it (`wgpu`'s target let a channel ring past
  its alpha at an edge into transparency, brightening the background by
  up to 20 levels where the software backend clamped it).
- A group is cut where it paints, not where its surface's texture ends
  (round 8): `Composite`'s new `cut` is the shape a group paints — its
  extent and each member's footprint cut by its explicit clip, as up to 8
  rectangles by their edges in `f64` (past 8, the two whose union adds the
  least area are merged). Both backends ramp each rectangle's edges as a
  quad's and take the largest coverage, and read the texture past the
  layer's grid as recorded (its gutter) rather than clamped to the grid's
  edge; a rebased far tile has the cut moved to its corner
  (`Cut::moved`). A member far up whose footprint was wider than the
  layer moved the right edge out and a minified layer's edge bled past it
  (24 to 66 pixels a frame); clipping no longer depends on how far a
  surface's texture reaches or where its tiles end. The composite's
  uniform `Params` is 448 bytes. Not cut yet: a group flattened in a 3D
  context, and glass reading a group's surface.
- An infinite corner radius is the largest that fits (round 7, decision
  3), as CSS takes a huge radius, where it was a square corner (0 in
  `paint::normalise_radii`, `NaN` from the composite's `clamp_radii`):
  the limit of every infinite radius growing alike, so each finite radius
  beside one goes to 0 and each infinite one to the smallest, over the
  sides it meets, of the side's length over the infinite radii on it —
  all four infinite is a capsule. In gradient shapes (elliptical radii
  per axis) and in the composite mask, pane of glass, genie corners and
  3D context (through `clamp_radii`), on both backends; `NaN` and
  negative radii stay 0.
- Exact corner coverage for gradients (round 7, decision 4): **pixels
  near every rounded corner change.** A gradient's elliptical corner
  covers a pixel by area — the square's area in the rectangle less what
  the corner cuts away, its two arc bands integrated by three
  Gauss–Legendre points between the points where the arc crosses the
  pixel, solved exactly — instead of the box filter of the ellipse's
  tangent half-plane. Against the `f64` reference over 5000 + 5000
  random shapes the worst error of `paint::coverage` fell from 0.072 of
  a pixel to 4.8·10⁻⁵, and by a corner curved more tightly than the pixel
  from 0.302 to 4.7·10⁻⁵; the renderer's pixels now differ from it by
  quantisation alone (at most half a step; they were 0.27 off by a sharp
  corner). The stated tolerance is 10⁻⁴ (was 0.07, and 0.35 by a sharp
  corner). The shader does the same arithmetic in bounded loops; CPU and
  GPU stay byte-identical. The gradient evidence's corner classes keep
  their 1-step maximum, with more pixels exact (Corners 94.4 % → 95.0 %,
  CornerDiscontinuity 96.2 % → 96.9 %; CPU and the RTX 3050 alike). The
  composite mask, pane of glass and 3D context keep their signed-distance
  ramp: under an arbitrary affine or projective map it is a different
  model, which this does not change.
- Shaders audited for compiler algebra (round 7, item 6): every `wgpu`
  shader was searched for sums whose rounding a compiler could fold or
  reassociate away. A probe (`tests/shader_algebra.rs`) shows what each
  adapter does: the RTX 3050's Vulkan compiler folds `(s + h) − (s − h)`,
  `(a + b) − a`, `f + (x − f)`, `(y − o) − (x − o)`, `1 − (1 − x)` and
  reassociates `((r + w) − r) − w` to 0; Intel's and llvmpipe's fold
  `(a + b) − a` and `f + (x − f)`; none reassociates distinct operands,
  distributes a product or fuses a multiply-add in the probe. One defect
  followed: the gradient's exact disk and fan integrals test each piece's
  resolution in its period (`piece`), which the RTX 3050 folded, so a
  repeating radial gradient whose stops start 10⁸ px out drew its centre
  pixels black or wrong (196 levels off the CPU); the test now passes
  through `opaque`, and all three adapters draw that gradient within one
  level of the CPU. The
  composite, 3D-context, blur, reduction and hash shaders hold no such
  pattern (the latter two are integer arithmetic) and are unchanged.
  Not yet done: tests aimed at each `opaque` guard and ablations showing
  which are needed (`docs/known-issues.md`, "Deferred").
- Conic edges far from the centre under stretched footprints (review
  round 8): past 16 reaches of a conic centre the filter took the angle
  as affine across the footprint, so an edge's ray, which tilts across
  it, was placed as if parallel to the radius. A repeating Oklch conic
  gradient's seam near the end of a needle-thin footprint 62 units out
  was 2.05 steps off a converged reference (far case 730 of
  `FILTER_FAR_CASES=600`; 580 counted from the far class's own start).
  `conic_bend` now measures the edge misplacement in closed form and
  `conic_split` cuts such a footprint into pieces, in proportion to its
  columns, until each is within a third of a step, on the CPU and in the
  shader alike; 0.002 steps there, the far class 2.054 → 0.285 over 600
  cases, the neighbouring sweep (hard sectors, isotropic, 4:1 and needle
  footprints, 20 to 300 reaches) 2.60 → 0.26.
- A dithered opaque gradient stays opaque (review round 8): a fully
  covered opaque pixel's alpha, a sum normalised by its weights' own mass,
  came out up to 5.1·10⁻⁵ under 1, and the dither, which kept only an
  exact 1, stored 254 at random — on the CPU and on all three adapters, at
  different pixels, so over white a level of every channel, and two
  between the backends where the colour's dither also differed (the
  llvmpipe "repeating radial @1.5, dithered, over white" difference of 2,
  present before round 7's shader fixes too). `paint::OPAQUE` (new):
  from `1 − 2⁻¹²` alpha is opaque, on both backends
  (`a_dithered_opaque_gradient_stays_opaque_on_both_backends`).
- A GPU budget shared across processes (round 8): a headless `wgpu`
  renderer (this crate's tests and downstream `iced_test` runs alike) takes
  a device slot and units of video memory (exclusive `flock`s on lock files
  in `$XDG_RUNTIME_DIR/luminate-gpu-permits`) before it requests its device,
  and keeps them until the device is gone; the kernel releases a killed or
  crashed holder's. The RTX 3050 laptop GPU (4 GiB, driver 615.78.08)
  refuses devices past 64 in one process, past about 103 across processes,
  and when its memory runs short (nine devices failed while a game held
  3.2 GiB), so two GPU test binaries run side by side (the ignored suite and
  the differential sweep) failed renderer creation. GPU workflows set
  `LUMINATE_GPU_PERMITS=on` (48 slots) or a positive slot count. The pool
  is off when unset or explicitly disabled with `off`.
  `LUMINATE_GPU_VRAM_MIB` sets the memory budget (default 3 072 MiB, or
  `off`), and `LUMINATE_GPU_DEVICE_MIB` sets a device’s estimate (default
  32 MiB).
  A heavy test builds its renderer inside `testing::gpu_permit::with_device_mib`
  (or its file's helper inside `weighted`, by test name; the heavy tests
  here carry their measured use, up to 3 200 MiB for `lod`'s perspective
  group, which so runs alone),
  a test requesting its own device holds `testing::gpu_permit::acquire()`
  (`tests/shader_algebra.rs` does). `LUMINATE_GPU_PERMIT_TIMEOUT` bounds a
  wait (default 30 min, then headless creation logs the cause and returns `None`) and
  `LUMINATE_GPU_PERMIT_LOG` records every acquisition and release.
  `tests/gpu_permits.rs` shows slots and memory shared between processes
  and a SIGKILLed holder's coming back.
  Running GPU test binaries side by side under the pool is not yet
  validated against running them one at a time (`docs/known-issues.md`,
  "Deferred").
- Springs and blends across all of `f32` (review round 5): a `Spring` runs
  its oscillator in `f64`, so a move across most of `f32`'s range no longer
  overflows (a scalar `Anim<f32>` from −`f32::MAX` to 0 read −∞, then NaN:
  `ω·x₀` past `f32`); a position a bounce carries past `f32`, or a velocity
  past it, reads saturated at ±`f32::MAX`. `Offset::lerp` blends in `f64`
  and rounds once, so far-apart ends (−`f32::MAX` to `f32::MAX`) blend
  finite with no fallback. The moving gradient-animation property now
  covers positions, colours and boxes over the full finite range.
- Eased animation across all of `f32` (review round 6, P2): an ease
  blends `from + (to − from)·eased` in `f64`, rounded once and saturated
  at ±`f32::MAX`, so a move across most of `f32`'s range no longer
  overflows (gradient stops and hints eased linearly from −`f32::MAX` to
  `f32::MAX` read +∞ by the second frame; a scalar track did too), and
  an easing that overshoots past `f32` stops at its edge, as a spring's
  bounce does; an easing that returns `NaN` holds the value shown. The
  transform functions and decomposed matrices a transition blends do the
  same (`scale(−MAX) → scale(MAX)` read `scale(∞)`), and a 2D matrix blend
  recomposed past `f32` is discrete, as a 3D one already was. So do the
  `Interpolate` blends of lengths: `Length` (−`f32::MAX` to `f32::MAX`
  read `Length(∞)` at `t = 0.5`), `Offset::lerp` and `LengthPercentage`
  expressions saturate where a `t` outside `[0, 1]` extrapolates past
  `f32` (`translate(−MAX) → translate(MAX)` at 1.5 read `∞`); a copy a
  period on still overflows, which is how it is found not representable. Renormalising
  a hue saturates a far target or start the shift takes past `f32` (the
  value still moves by exactly the shift), and a snapshot's summed weight,
  velocity and target saturate. The gradient-animation property runs
  under every curve family too: springs to the 0.9 bounce maximum, every
  `Easing` and custom ones overshooting far either way, delays, and
  counted, alternating, gapped and endless repeats.
- Corners across all of `f32` (review round 6, findings 5 and 6): radii
  are normalised ("Overlapping Curves") in `f64`, so radii whose sum
  overflows still scale (`with_corners(f32::MAX)` on a 100 px square drew
  square corners; now 50 px), and a corner's coverage is formed with
  nothing squared past `f32` or below it (a circle of radius 10²³ painted
  its excluded top-left pixel: the squared gradient underflowed to zero
  and dropped the corner), measured from the nearer edge so a huge
  corner's long sides keep pixel precision, and on the GPU without
  dividing by a radius past 2¹²⁶ (which may flush to zero: `f32::MAX`
  corners were dropped on the GPU only). The same class in the composite
  mask, pane of glass and 3D context: `clamp_radii` sums in `f64`
  (`border::Radius::from(f32::MAX)` gave square corners), a side's length
  and an arc's or the genie's reach are no longer squared (a mask past
  10¹⁹ units lost its straight edges' anti-aliasing on the CPU; the
  shaders' `length` may square too, and their divisions by such lengths
  are scaled as the gradient's are), and a clip polygon's edge past
  `f32` gives a finite half-plane (from −2·10³⁸ to 2·10³⁸ it was `NaN`).
  Property-tested against an `f64` box-filtered reference over the full
  range, through the public renderer on both backends.
- Gradient detail far from the origin (review round 6, findings 3 and
  4): each field is measured from its own origin (`Field::origin`: a
  linear line's start corner, `t = (p − start)·d`; a radial or conic
  centre), placed on the device in `f64` and handed to the filter
  relative to it (`Resolved::pixel_local`), on both backends, live and
  frozen (a snapshot's texels are placed and sampled in `f64`, on the GPU
  relative to the first uploaded one). One-pixel stripes at a box's near
  edge drew uniform grey in a 5e9 box (from its centre, `p − centre`
  rounded the first pixels to one value); they now draw as in a
  2 048-unit box for boxes to 3·10³⁸ (to 2³⁶ with the near edge on the
  right, to 2³⁰ frozen), and `to right` is exactly horizontal (`cos 90°`
  tilted it 6·10¹³ units at the top of a 10³⁰ box). Runs of whole
  segments are summed from a moment tree whose nodes are local to their
  own segments (`filter::whole`), not as differences of prefix sums from
  the line's start: five identical opaque greys 10⁶ along the line drew
  0.5017 with alpha 1.0035 (the reviewer measured .515625 and 1.03125),
  and now draw their colour (tested to 10⁹ along) (`Segment` loses `p0`/`p1`,
  `Packed` gains `moments`, `Field::Linear` is `{ start, direction }` —
  `{ origin, direction }` since round 7, measured from the first stop —,
  `SEGMENT_LEN` is 6). The dither's
  anchor is placed in `f64` too. On the GPU, sums whose rounding the
  filter relies on pass through `opaque`, hiding them from the compiler's
  algebra (the test machine's Vulkan driver folded `(s + h) − (s − h)`
  into `2h`: transparent pixels
  among stops 10⁸ along the line, on the GPU only). The filter-accuracy
  property gains far classes (near the origin of boxes 5e3 to 3e38: 140
  steps before, 0.14 now; stops 10² to 10⁴ along the line: 33 before,
  0.02 now), and `far_content.rs` the same on screen on both backends.
  Limits: `docs/design/gradient.md`, "Far from the origin".
- Degenerate radial filtering (review round 5, findings 4 and 5): a
  zero-width ellipse (`t = |x − c|`) is filtered exactly across its cusp
  from the footprint's x extent alone (fixed subdivisions gave 0.959 for
  an expected 0.98 at the reviewer's pixel, 5.4 steps), and no longer
  takes the radial `far` shortcut, so stretching a footprint along y,
  where the field does not vary, changes nothing (a y-stretch of 10⁸
  turned 0.025 into 1.0); its dither flatness is decided from x alone
  too. A radial pixel is integrated over the radii it covers wherever
  the circles bow across its footprint, not only near the centre
  (`curves_across`, 0.75 steps at a repeating ellipse's seam before), and
  the near-centre gate is measured in the ellipse's metric. The radial
  disk integral keeps radii that round to one `t` (they once made a NaN
  mass and a 2-step fallback), finds circles far smaller than an edge's
  distance from the centre (edge-frame crossings; 1.3 steps lost to
  cancellation on a needle-thin footprint), fits each piece's density to
  the exact areas of its halves instead of the noisy angle `Θ(τ)`, and
  takes every angle by the shared `atan2` polynomial (with the GPU's
  built-ins and `Θ(τ)`, a 1000-to-1 ellipse drew 3 steps from the CPU;
  with the polynomial alone, 2). The filter-accuracy property
  covers zero-width, zero-height and thin (to 10⁴ to 1) ellipses, hard
  stops and y-stretches to 10⁸; over 5 000 cases against the reference
  (next entry): within 0.09 of a step, 0.07 at radial
  centres. `degenerate_radials_agree` checks both backends.
- The filter's oracle checked (review round 5): the brute-force `f64`
  reference reports its own convergence — an error estimate per pixel
  (the leaves' differences from their quarters, summed), the leaves left
  at the maximum depth, and whether a cell budget ran out — and the
  filter-accuracy property no longer compares against a reference that
  has not converged to 0.05 of a step after up to three more levels: it
  fails, naming the case, or, on a repeat narrower than the footprint,
  lists it as not verified (134 of 5 000, all repeating thin ellipses).
  The estimate now also compares each cell with a 5×5 Gauss–Lobatto
  rule where its exact `t` interval reaches a stop or seam, and such
  cells are split to depth 7 regardless: the nested Gauss–Legendre
  estimate was blind to an edge beside a cell's midline (a ring edge at
  a dyadic position: 0.17 of a step off, estimate 0.005) and to stripes
  narrower than the nodes' spacing. New closed-form cases
  (`gradient/oracle_tests.rs`: hard stops under rotated, sheared and
  needle footprints, narrow stripes, clamped ramps, zero-width bands,
  zero height, conic wedges, hard and repeating rings, by exact polygon
  and disk areas) check the filter (within 0.025 of a step in all 286)
  and the reference (never beyond its own estimate);
  `the_reference_converges` measures it against a deeper one (600
  cases: never beyond its estimate, at most 0.012 of a step off where
  converged; the round-4 reference converged falsely on two thin
  ellipses, 0.11 and 0.084 off, now run by default). The global minimum
  depth stays 4: depth 7 fixes those two too, at 6 to 70 times the time,
  where the feature depth costs at most twice.
- Test hooks scoped to the drawing thread (review round 4 follow-up): every
  setting and counter of `iced_texture_cache::testing` (`force_tiles`,
  `exact_sampling`, `cull_members`, the clip and gradient simulations,
  `content_draws`, `discovery_counts`, `live_clips`, …) acts on, and counts,
  what is drawn on the thread that sets or reads it; GPU primitives carry
  their thread's settings and counters into the pipelines, which build
  their clip and segment stores at the first `prepare` and rebuild them
  when the settings change. `snapshot_tiles` now takes the renderer, and
  snapshot tiles are aged by the frame boundaries of the stores that drew
  them, not of every renderer in the process. `testing::probing_wgpu` runs
  a closure under the probe lock (the Vulkan loader's concurrent-instance
  crash). `iced_animate::testing::scale_factor_on_this_thread` puts a
  scale factor in force on one thread. The test binaries' locks
  (`ALONE`, `RENDER_LOCK`, `one_at_a_time`) are gone: their tests run in
  parallel, `tests/differential.rs` runs its seeds on parallel threads
  (`DIFFERENTIAL_WORKERS`), and `TEST_DIGEST=1` prints a digest of every
  frame a test reads back, for comparing runs.
- Tiled layers at extreme extents (the tile-overflow class): the grid a
  layer's tiles are addressed on is at most 2²⁴ texels a side — a window
  of the layer's grid around what is in view, at the layer's own
  resolution, so content far away never lowers the resolution of what is
  in view (recording the whole layer coarser to fit made a small
  on-screen checkerboard lose its black pixels when a 10¹⁰-unit spacer
  followed it in the same layer; content was cut at `u32::MAX` texels
  before that); a group surface grown to a far member, or over a layer
  longer than a grid, is tiled around what is in view at full resolution
  (it overflowed `i32`: a panic in debug, nothing drawn in release), its
  near edges on the grid of level 4's texels (an overflow off screen to the
  left shifted a minified view's pixels); the software resampler no
  longer panics on a layer thinner than one of its texels; tile, area and texel arithmetic is `i64`/`f64` (a coarse tile
  past 2³¹ texels overflowed), each tile edge the grid line rounded once;
  the open ends of a tile's part are relative to the layer (the fixed
  ±10⁶ dropped content past a million units and let the backends diverge
  on the last tile); finding a frame's tiles looks only at the cells in
  view (24.5 million a frame at 3·10⁹ px before); levels go to 14, levels
  past 4 assembled from areas drawn two levels finer, so a coarse tile
  costs at most 324 area draws; glass reads only the cells of the extent
  (a far or huge pane preimage overflowed or never ended); a view
  narrower than `f32`'s spacing far along a layer still finds its tiles;
  and tiles past 2¹⁶ texels from the origin are composited from their own
  corner in `f64`, so a one-pixel pattern twelve million pixels along is
  exact on both backends. `testing::tile_work` counts the cells looked
  at and tiles recorded. Tested from 2·10⁴ to 3·10³⁸ px on both backends
  (`tests/extremes.rs`), and with far content of any reach added to a
  layer leaving its on-screen pixels unchanged (`tests/far_content.rs`).
- A clip with more planes than one `wgpu` clip store holds is drawn from a
  coverage mask computed on the CPU by the same rule, in tiles within the
  texture limit, in the composite's own slot (it was not drawn).
- The `wgpu` composite's clip storage never grows past the device's limits:
  a frame with more clip planes than one store holds splits them across
  stores, each composite bound to its own
  (`testing::simulate_clip_plane_limit`, `testing::clip_pages`).
- `iced_animate` structured springs: `LengthPercentage` expressions,
  `TransformOrigin` and gradients animate number by number under
  `Motion::to`, with leaf correspondence by structure, velocity kept on
  retarget, nodes entering at coefficient 0 and removed exactly when they
  rest there, and no depth caps.
- `iced_animate::values`: `Length` (absolute) and `LengthPercentage` (an
  allocation-free affine `Offset`, or `min()`/`max()`/`clamp()`
  expressions), resolved against an explicit reference length and
  interpolated as CSS Values 4 mixes.

#### iced_animate

- `transform`: CSS 2D transforms as backend-free arithmetic. `Affine` (CSS
  `matrix()`: `with_translation`, `with_scale`, `with_rotation`,
  `with_skew`, `then`, `around`, `inverse`, `map_point`, `bounds_of`,
  `to_local` and `hits` for hit-testing, `decompose`; `is_translation`,
  `is_axis_aligned` and `to_transformation`, all exact, and
  `deviation_from` to measure whether a simpler map is close enough over
  given content, infinite when a corner overflows; `bounds_of` is NaN when
  one does);
  `TransformFunction` and `TransformList` (`<transform-list>`, built with
  `translate`, `translate_x`, `translate_y`, `scale`, `scale_x`, `scale_y`,
  `rotate`, `skew`, `skew_x`, `skew_y`, `matrix`, `to_affine`); `Offset`
  (`px + percentage`, kept unresolved until the box is known);
  `TransformOrigin`; `Decomposed` (CSS Transforms 1 §11.2 decomposition and
  interpolation); `Transform`, the placement type composites are drawn
  under; and `Interpolate`. `TransformList` interpolates by CSS Transforms 1
  §9: identity padding, function-by-function interpolation of matching
  pairs and primitives, and a matrix blend of the remainder that keeps its
  percentages; a singular matrix makes the whole list's animation discrete,
  as §9 requires. `Affine::determinant` and `Affine::inverse` work in `f64`,
  so a map whose determinant overflows `f32` still inverts exactly, and an
  inverse that cannot be held in `f32` is `None` rather than a collapsed
  map.
- `Motion::transition(key, curve, value)`: animates an `Interpolate` value
  (a `TransformList`) through a 0→1 progress, idempotently; a retarget
  starts from the current pose, and every handle on the key — including one
  obtained before the retarget — reads the same ends, lock-free. The ends
  are tagged with the run of the progress they belong to, so a read never
  pairs new ends with old progress, even on another thread, and concurrent
  first declarations of a key share one pair of ends. `target()` is where
  the progress comes to rest — the start again after an even number of
  alternating runs — not merely the declared end. Reusing a key across
  `transition` and a plain track (`to`, `play`, `enter`, `retire`, `get`)
  is reported like a type mismatch.
- `Motion`: a tree-external animation engine with keyed tracks (`MotionKey`,
  `key!`), `to`, `to_set`, `play`, `enter`, `retire`, `presence`, `get`,
  `end_build`, `collect`, `track_count`.
- `Spring` and `Decay`: widget-owned animated values, ticked by the widget
  itself. `Spring::with_velocity`, `Spring::is_settled_within` and
  `Decay::{rest, is_settled_within, NORMAL_RATE}` suit a scroll offset:
  a glide that keeps its momentum, and a fling that coasts to a stop.
- `Anim::target()`: where a track is headed, read without a lock like
  `Anim::get()`, for a widget that needs the end of an animation before the
  animation gets there — laying text out at its final font weight, say.
- `Anim<T>` handles resolved inside widgets; `Animatable` for `f32`, `Pixels`,
  `Vector`, `Point`, `Size`, `Rectangle`, `Radians`, `Color`, `Padding`,
  `Radius` (`MAX_COMPONENTS` = 4); `AnimLength`; `motion_set!` / `MotionSet`.
- Curves: closed-form springs (`SpringParams::new(bounce, duration)`) and
  eases (`Easing`), `Curve::delayed`; presets `curves::{SMOOTH, QUICK, BOUNCY,
  STRUCTURAL, FADE, COLLAPSE}`.
- A spring's `duration` is a perceptual duration, calibrated exactly as
  SwiftUI's `Spring(duration:bounce:)` is (`stiffness = (2π / duration)²`,
  `damping = (1 - bounce) · 4π / duration`), so values quoted for Apple's
  springs can be used unchanged. The spring is ~99 % of the way there when the
  duration elapses; full settling takes about 1.6x longer. The spring stops
  the frame nothing visible remains ahead of it — the excursion still to
  come, not the speed right now — so it never lingers below a pixel long
  enough to drift past its target and turn around. The shipped presets
  run shorter than Apple's own, whose durations are tuned for touch.
- `curves::sharp::{SMOOTH, QUICK, BOUNCY, STRUCTURAL}`: the same four springs
  about 1.6× brisker again, for interfaces that want to feel immediate.
- `Tier::{Composite, Paint, Layout}` invalidation per track; `TickStatus`.
- A frame spends real elapsed time, but only time a frame could have been
  drawn in. Frames are produced on demand, so an interface at rest draws none
  at all, and the gap before an animation starts is not motion anybody missed:
  the frame that follows a tick which left everything settled restarts the
  clock and advances nothing, exactly as an engine's first tick does. Past
  that, one frame spends at most 1/15 s, so a stall — a pipeline compiling, a
  window returning from behind another — resumes an animation where it stopped
  instead of teleporting it to the end.
- `path`: vector paths normalised into cubics (`PathData`, `PathBuilder`,
  `PathData::parse` behind `svg-path`), `DrawRange`, `Morph`, `MotionPath`,
  `Pose`, `Fit` and `Placement`.
- `widget::path` (feature `geometry`): a path whose stroke, fill, drawn range,
  morph and pose are resolved in `draw`, with its geometry cached while
  nothing moves; `.morph(params)` follows a changing target, optionally
  carrying velocity across a retarget.
- `Anim::map`: a handle derived from another track's value, holding that
  track like any handle.
- `Repeat` and `Curve::repeat`: runs counted in total, `alternate` in reversed
  time, `gap` between runs; a forever track is collected like a settled one.
- Widgets `widget::{Shape, Sized, Host}` with `shape()`, `sized()`, `host()`
  (under `widget` only; the engine and value types live at the root).
- `Sized` starts as fluid as its content, the way an iced `Container` does:
  it fills an axis the content fills and shrinks to fit it otherwise, so
  `sized(progress_bar(..))` is as wide as the bar would be on its own
  rather than laid out compressed to nothing. A content's fixed size is not
  inherited, which is what leaves room for the padding around it.
- `Sized::{offset, offset_x, offset_y}`: moves the content where it is
  drawn, leaving the layout and the siblings alone, so an animated offset
  costs a redraw per frame and never a relayout (`Tier::Paint`). Pointer
  input and overlays follow the content; under a `collapse` the clip stays
  with the box. A non-finite component is drawn as `0.0`.
- `Sized::pixel_snap`: while its size, padding or collapse animates, the
  box moves in whole device pixels, on a grid through where it rested for
  the first half of the way and through its target for the second, so it
  leaves and lands exactly and the one fractional step falls mid-motion.
  Text sits on whole device pixels vertically and everything else does
  not, so a gliding layout moves its text in jumps against its own
  background; snapped, both take the same steps. `scale_factor`,
  `set_scale_factor`, `snap_toward` and `snap_between` expose the device
  pixel it snaps to; `iced_texture_cache`'s renderer publishes the scale
  factor of every frame it presents, the application's own scale included.
- `Sized` keeps a content's `FillPortion` rather than widening it to
  `Fill` as an iced `Container` does.
- `Shape::pixel_snap(PixelSnap::{Auto, Always, Never})`: when the quad is
  rounded to the pixel grid. iced's `crisp` feature rounds *both* edges of a
  quad, so a moving one changes size in whole-pixel lurches — but switching
  the rounding on or off displaces the shape by up to a pixel, which makes
  *when* it changes as visible as whether it is on.
  The default `Auto` snaps only while the bounds stand still, and a shape
  whose size is bound to a track never snaps at all, settled or not: the
  alternative is a step onto the grid on the one frame the motion ends. A
  shape moved by an *ancestor* still pays that step — it can see its own
  tracks, but only that its bounds changed, never by how much of a device
  pixel — so `Never` is the answer there.
- Depends on `iced_core`, `log` and `arc-swap` only.

#### iced_texture_cache

- 3D rendering contexts on both backends: `Layer::perspective`,
  `perspective_origin`, `transform_style` and `backface_visibility`. A
  `Preserve3d` layer and the members it keeps in 3D are ordered exactly by
  `transform::scene::order`, intersecting planes cut where they meet, every
  edge inside covered by four samples per pixel (multisampled on wgpu, the
  same algorithm on the CPU), translucent planes blended back to front per
  sample, and the pointer finds the plane in front by `scene::front_most`
  over the same geometry. `ContextPlane` and
  `TextureRenderer::draw_context` (required; with `transformation`) draw
  one; the `transform3d` example shows crossing cards.
- The retained compositing scene: each `Layer` keeps a node holding its
  picture, its members and where each lies in its content (translation and
  clip). The scene is drawn from the nodes, with no traversal of the
  widget tree unless a member's content needs recording. Members are
  composited directly under their ancestors' maps — rotations, skews and
  perspective included — clipped by convex polygons luminate applies
  itself, with the same edge coverage on both backends, the near-plane cut
  included; surfaces only for group opacity, corner masks, warps, morphs
  and glass. Rendering strategies per layer: a texture; live
  (`live_at_rest` members replay a kept `DisplayList` at their place); or
  tiled (content larger than one texture records the tiles of its visible
  part through its widget's own drawing).
- `iced_texture_cache::DisplayList`: a layer's content kept by
  `TextureRenderer::capture` and drawn again by `replay`.
- Headless wgpu renderers serialise instance and adapter creation in the
  process, so parallel tests no longer crash the Vulkan loader.
- `Layer` and `layer(content)`: a compositing layer that keeps its texture in
  the widget tree unless given one with `Layer::cache`. A layer that must be
  drawn as one picture with its members — faded, rounded, warped, morphed,
  or under a map iced cannot express — composites them into its *surface*
  first, re-composited (never re-rasterised) when a member changes; a pane
  of glass over a layer reads its own plane and its members, flattened.
- `Cached::transform(impl Into<Anim<TransformList>>)` and
  `Cached::transform_origin(impl Into<Anim<TransformOrigin>>)`: rotate,
  skew, mirror, scale non-uniformly and apply matrices to a composite, about
  an origin, at `Tier::Composite`. Both backends resample through the
  configured `FilterQuality`, anti-alias the quad's edges and corners across
  one device pixel — a fractional axis-aligned edge included — and map the
  pointer through the inverse; nested transformed caches compose. Rounded corners, and a frosted
  pane's edges, ramp across one device pixel under any stretch or skew, with
  distances to sides and vertices measured on screen. Whether a map counts
  as a translation, as axis-aligned or as something iced can draw live is
  measured in device pixels over the content (1/64 px), not by a
  coefficient epsilon, so `live_at_rest` no longer drops a slight skew from a
  large layer; a `Cached::scale` a hair off one is no longer rounded to one.
  A map with finite coefficients that overflows `f32` on the way to the
  screen (`scale(1e20, 2e20)`, say) draws what `f32` can place or nothing,
  never a non-finite value handed to a backend, which panicked on the
  software backend; and on wgpu a composite larger on screen than the
  device's texture limit no longer fails validation. `iced_texture_cache::transform` re-exports
  `iced_animate::transform`.
- `testing::resample_count`: software resamples run, for tests.
- Example `transform`.
- `Cached` / `cached()`: records a subtree into a texture and composites it
  with animated `translate`, `scale`, `opacity`; `supersample`,
  `supersample_in_motion`, `pixel_snap(PixelSnap::{LayoutOnly, Auto, Always,
  Never})`, `filter_quality`, `auto_invalidate`; automatic invalidation
  when the content reacts, nested caches propagate to their ancestors.
  `LayoutOnly` is the default: it is the only policy whose rendering never
  switches modes, so a layer carried by an animating ancestor cannot glide
  sub-pixel and then land on the grid in a single frame at the end of the
  transition. `Auto` keeps the smoother motion and pays for it with that
  frame.
- `Cached::live_at_rest`: draws the content live, in place, whenever nothing
  needs a texture, and records only while the layer moves. It lets an
  animation wrapper stay in the tree permanently, so the content keeps its
  scroll offsets and focus, for no record at rest. Leaving live drawing
  invalidates the texture, so content that changed at rest is never shown
  stale when the next movement starts.
- `Cached::border_radius`: cuts the composite to rounded corners, which
  nothing in iced does for a texture. Radii past half the rectangle are
  clamped to a capsule on both backends alike, and the edge ramps across one
  device pixel. A layer with corners is never drawn live.
- `Cached::genie(progress, GenieShape)`: a non-affine collapse into one of
  the content's corners (`Warp::Genie`, `Genie`, `Corner`,
  `MAX_STRETCH_POWER`), evaluated per pixel in the composite shader at
  `Tier::Composite` — no mesh, no re-record. `GenieShape` tunes the band the
  rows converge on (`target_width`), each row's lag (`stretch_power`) and the
  side curve (`curve_in`, `curve_out`). The `border_radius` corners keep
  their on-screen radius however far the rows are squeezed. The pointer
  follows the picture. The software backend draws a scale about the same
  anchor instead.
- `Cached::morph(progress, Morph)`: carries the content into another
  rectangle the way an app's screen closes into its icon on iOS. The frame
  the content is shown in travels to `Morph::target` and takes its size,
  proportions and corner radius; the content is scaled uniformly to cover it
  and cropped, never stretched. A transform, a clip and the composite's
  rounded mask at `Tier::Composite` — no re-record, no relayout. `Morph` is
  the straight path; `MorphPath` lets an application choreograph its own —
  position, size and corners on their own schedules, along a curve — and
  `MorphFrame::cover` gives whatever has to follow the content, such as a
  shadow drawn outside its texture, the same frame. The pointer follows the
  picture.
- `Frosted` / `frosted()`: a pane that composites a blurred copy of another
  `Cached`'s texture — the part lying under it, read through the map the
  source was drawn under — blurred once per rasterisation of the source
  (`Frost`).
- `FilterQuality::{CatmullRom, Bilinear, Snap}`: the reconstruction kernel used
  when a texture is composited between device pixels. Chosen from the graphics
  adapter by default (`CatmullRom` discrete, `Bilinear` integrated, `Snap`
  otherwise; `Bilinear` on the software backend), forced process-wide with
  `set_filter_quality` and read back with `filter_quality`, and overridden per
  widget by `Cached::filter_quality` / `Pager::filter_quality`. `Snap`
  overrides `PixelSnap`.
- `Pager` / `pager()`: a sliding page stack with per-page textures and
  interpolated height (`current`, `motion`, `curve`, `width`, `max_height`,
  `filter_quality`, `pixel_snap`). `pixel_snap` applies to the sliding frames
  only and treats the axes separately: both `LayoutOnly` (the default) and
  `Auto` snap the vertical axis, which a slide moves only through its height
  interpolation, and leave the horizontal one fractional so the slide still
  glides. That puts one axis at integer phase, where the composite shader
  collapses its kernel from 9 taps to 3 and stops resampling the page
  vertically. `LayoutOnly` additionally snaps the pager's own horizontal
  origin, so a layout shift under a running slide cannot move the resampling
  phase; only the slide does.
- `ContentStack` / `content_stack()`: the same sliding page stack reached
  from the other side. A `Pager` puts the slide in the layout, so
  hit-testing and overlays need no correction and the composited origin has
  to be split into the moving part and the still one; a `ContentStack` lays
  its pages out in a fixed row and puts the slide in the *composite*. Because
  a page's layout box does not move, there is nothing for the device grid to
  quantise, and the resting frame is computed by the same expression as the
  sliding one — so the frame the stack stops compositing and starts drawing
  its page directly puts every pixel where the previous frame had it. The
  price is that everything asking "where is this page?" is corrected by hand.
  Reach for it when the transition has to be flawless; `Pager` when that
  correction is not acceptable.
- `TextureCache` handles with `id`, `invalidate`, `is_invalidated`,
  `record_count`, `generation`; `TextureCacheId`.
- `Renderer` and `Compositor` for wgpu and tiny-skia (optional features, at
  least one required), the `Element` alias, `Backend`, and the open
  `TextureRenderer` trait (`record` → `Record::{Fresh, Reused, Uncacheable}`,
  `draw_cached` with a `Composite`, `draw_frosted`, `filter_quality`).
- Surface-format selection that never picks a float format for web colours.
- Re-exports `iced_animate`.

#### iced_page_router

- `Router<Context, Theme, Renderer>` with `add`, `navigate`, `navigate_with`,
  `navigate_index`, `replace`, `back`, `forward`, bounded deduplicating history
  (`history_len`), `mouse_navigation`, `pages()` → `PageInfo`, typed `page` /
  `page_mut` / `message`, `view`, `update`, `subscription`.
- `Page` trait with `Lifecycle::{Drop, Suspend, Resident}`, `on_enter`,
  `on_navigate(options)`, `on_suspend`, `on_resume`, `into_snapshot`,
  `restore`, `background_subscription`.
- `Action` (`none`, `task`, `navigate`, `navigate_with`, `back`, `forward`,
  `replace`, `and_task`, `and_navigate`), `Navigation`, `RouteMessage`,
  `PageMessage`, `Payload`, `NavigationError`.
- `Registry` keyed by `Key` types holding `Shared<T>` values.
- Depends on `iced_core`, `iced_runtime` and `log` only.

#### iced_luminate

- `Luminate`: theme + motion engine; `host`, `button`, `input`, `sidebar`,
  `header`, `card`, `pager`, `tabs`; `Luminate::load_fonts()`.
- `Luminate::load_fonts()` registers the upright and italic faces straight
  into iced's font system, called once in `main` before `iced::application`,
  and declares each again at every weight in `typography::DECLARED_WEIGHTS`
  (every round hundred but the native 400). The text stack (cosmic-text 0.15)
  takes the default family only at an exact declared weight, and a variable
  font declares one weight. So without the extra entries, asking the kit's
  family for Medium silently rendered in a system font, and any hundred left
  undeclared lost to whatever else ships it (DejaVu Sans at 200, Noto Sans
  at 900). The weights *between* the hundreds need no entry: nothing
  declares 437, so the exact-match set is empty for every family at once
  and the family query decides. The entries (`typography::declare_faces`)
  differ from their face only in the declared weight and read the same
  embedded bytes, so each is still the variable face that renders an
  animated weight between the declared ones, and none copies the file.
  Sixteen patched copies handed to `Application::font` instead cost about
  30 MB, since iced keeps each buffer and copies it again into its font
  database.
- `descriptor::{Button, ButtonContent, ButtonHierarchy, ButtonSize, Input,
  Sidebar, Header, Axis, ShadowSide, Card, Pager, Tabs}` as plain data with
  builders.
- `Header` mirrors the Sidebar collapse mechanics with a horizontal default,
  a white light-theme surface and an external `0 2px 20px` shadow. Its
  `ShadowSide::{Leading, Trailing}` selects top/bottom in horizontal mode and
  left/right in vertical mode.
- `Tabs` takes the tabs, the `active` index, a `width` and `on_select`; the
  selection backing and separators animate on the kit's engine, and the bar's
  colours and metrics come from `TabsTheme` (`Theme::tabs`) through
  `widget::tabs::Catalog`. Tabs are `TabItem`s (a label); the kit draws the selected one in the active colour and weight and the rest in the inactive look.
- `Card` holds one `content` element rather than a page stack of its own:
  pages that slide are a `Luminate::pager` passed as that content.
  `Card::no_content_screen` stands in while there is none,
  `Card::disable_decorations` drops the header and `Card::clip` clips the
  card to its bounds.
- `theme::Theme` (`LIGHT`, `DARK`) implementing `iced::theme::Base` and the
  `Catalog`s of every widget the kit uses; token structs,
  `palette::{Palette, ColorScale}`, `typography::{TextStyle, TextSize,
  DisplaySize, TypographyTheme, styled_text, FONT, FAMILY}`; bundled Inter
  (OFL-1.1) behind `bundled-font`.
- Widgets `widget::{multi_border::MultiBorder, sidebar::Sidebar,
  header::Header, error_bubble::ErrorBubble, animated_text::AnimatedText}`
  with `multi_border()`, `sidebar()`, `header()`, `error_bubble()`,
  `animated_text()`; Sidebar and Header share `widget::collapsible_bar`.
- `widget::animated_text`: text drawn at an animated weight and size.
  `iced::Font` names nine weights and nothing between them, so while the
  weight moves the widget shapes its own `cosmic_text::Buffer` at an arbitrary
  `u16` weight and hands the renderer that buffer — which is what makes 437
  and 612 reachable, and what `DECLARED_WEIGHTS` was always for.
  `WeightLayout::{Live, Snapped}` chooses whether the line is measured at the
  weight of the moment (honest, `Tier::Layout`) or at the one it is heading
  for (still, `Tier::Paint`). The weight is rounded to a `weight_step` before
  it is shaped, on a grid anchored at the target so a settled animation is
  exact: every distinct weight is a font instance built and cached inside
  cosmic-text and an atlas entry per glyph, which is also why this is for
  labels and not for running text. A size is rounded to a `size_step` the same
  way; by default the step follows the length of the line
  (`default_size_step`), so one step moves its far end by at most
  `SIZE_STEP_REACH` (a quarter pixel), between `MIN_SIZE_STEP` and
  `DEFAULT_SIZE_STEP`. Both steps are fitted to the distance from where the
  text rested to where it is heading (`fit_step`), so the grid passes through
  the start as well as the target and the first frame of a transition is the
  resting text exactly. While a `Live` size moves, its line box is left
  unrounded, so it and everything after it grow smoothly rather than a whole
  pixel at a time, corrected towards each end's rounding so it starts and ends
  on the resting line box. `SizeLayout::{Live, Scaled, Composited}` either
  sets the line at the size of the moment (`Tier::Layout`), lays it out at its
  target and draws it scaled (`Tier::Paint`, nothing reshaped), or records it
  once as it was and once as it will be and composites every frame in between
  from the two textures: scaled, stretched to a line box interpolated between
  the two, and cross-faded, for the size and the weight alike. A composited
  transition reshapes and rasterises nothing per frame, and near either end
  draws its texture 1:1 on the device grid at the live text's sub-pixel phase,
  so it starts and ends on the resting text to the pixel. A weight that is not
  moving — a constant, or a track that has settled on a named weight — is
  drawn through the ordinary paragraph path, and so is a size moving on its
  own.
- `AnimatedText::opacity`: fades the text where it is drawn — the alpha of
  its colour on the paragraph and shaped paths, the opacity of the textures
  of a composited transition — for a redraw per frame and no relayout
  (`Tier::Paint`). Unlike fading it inside a `Cached`, the text stays live:
  it does not shift as a texture takes over, and a size or weight animating
  underneath keeps animating.
- `AnimatedText::pixel_snap`: while the size moves, the line box grows or
  shrinks in whole device pixels, leaving exactly from the height it
  rested at and landing exactly on the one it rests at, so the rows below
  a label that changes size move in step with the text in them, as
  `Sized::pixel_snap` does for any box. Height only, under
  `SizeLayout::{Live, Composited}`, at the renderer's own scale factor
  where it has one.
- `AnimatedTextRenderer`: what `AnimatedText` draws with. The kit's
  `Renderer` composites `SizeLayout::Composited` transitions; any other
  renderer that draws text, iced's own included, draws them live.
- `TextStyle::resized`: the same style at another size, with the line height
  the kit's scale gives that size, interpolated between steps and rounded to
  a whole pixel; `TextStyle::resized_exact` leaves it unrounded, for a size
  in motion.
- Re-exports `iced`, `iced_animate` (as `animate`), `iced_page_router` (as
  `router`) and `iced_texture_cache` (as `texture`); `Element`, `Renderer`,
  `Router` aliases.
- `canvas` now also enables `iced_animate`'s `geometry` and `svg-path`.
