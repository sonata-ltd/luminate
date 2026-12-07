# Filter effects

CSS `filter` and `backdrop-filter` on `Layer`s on both backends, plus the
`frosted` glass pane sharing the same Gaussian kernel and filter executor.

## Current architecture

- **`animate/src/filter/`:** backend-free CSS Filter Effects arithmetic,
  public as `iced_animate::filter`:
  - `mod.rs`: authored values (`Filter`, `FilterList`, `DropShadow`), omitted
    arguments, identities, clamps.
  - `matrix.rs`: Filter Effects 1 colour matrices (§9.6, §9.7), range
    analysis, and exact fusion.
  - `kernel.rs`: shared Gaussian kernel with box-texel weights computed in
    `f64` and reduced grids within a measured accuracy bound (`Accuracy`), for
    any σ.
  - `chain.rs`: compiles a filter list into executable passes (`Plan`),
    output extents, input reach (`input_for`), damage, and precision-aware
    error bounds (`IntermediatePrecision`, `Plan::error_bound`,
    `Plan::error_bound_for`, `Plan::meets_budget`, `Plan::meets_budget_for`).
  - `run.rs`: `f32` CPU executor (`Plan::run`, `Plan::run_mirrored`) used by
    the software backend.
  - `motion.rs`: structured spring/ease animation (`FilterAnimation`,
    `Target` implementation for `FilterList` via `Motion::to` /
    `Motion::to_with`).
- **`texture_cache/src/effect/`:**
  - `mod.rs`: `FilterJob` (offset, size, pre-filter rounded corners, mirror
    box, lattice anchor), `FrostPlan`, type-safe `Backdrop` / `RootBackdrop` /
    `NamedBackdrop` and `BackdropEdge`, analytic IEC 61966-2-1 sRGB conversion
    (`cache_to_working` / `working_to_cache`), and software execution
    (`run_software`, `run_software_streamed`).
  - `mapping.rs`: explicit backdrop placement and cross-window publisher
    identity (`SourceMapping`, `Mapping`, `Anchor`, `Fit`, `FitAlign`,
    `Publisher`, `DesktopOrigins`).
  - `gpu.rs` + single static `shader/effect.wgsl`: compiles one consolidated
    WGSL module (12 fragment entry points: `fs_load`, `fs_matrix`, `fs_taps`,
    `fs_halve`, `fs_reconstruct`, `fs_line`, `fs_broadcast`, `fs_taps_r`,
    `fs_halve_r`, `fs_reconstruct_r`, `fs_shadow`, `fs_store`) executing with
    standard floating-point / FMA arithmetic on `Rgba16Float` (4-channel) and
    `R16Float` (1-channel shadow blur) intermediates backed by a bucketed
    intermediate texture pool. Load and store passes convert analytically
    between sRGB cache textures and CSS Filter Effects' premultiplied
    encoded-sRGB working space without lookup tables, preserving half-float
    precision at low alphas, alongside analytic rounded-rect coverage and
    analytic WGSL cubic B-spline reconstruction.
- **`texture_cache/src/node.rs`, `glass_graph.rs`, `publication.rs`:**
  scene-level filter execution (including windowed/chunked filtering past one
  texture), backdrop-root prefix rendering, source-owned immutable
  frame-boundary snapshots, copy-on-write snapshot tiles, cross-window
  publication, feedback fixed-point settling, and 3D context flattening.
- **`filter_reference/` & `workspace_tests/`:** independent `f64`
  implementation from the CSS specs; reference integration tests against
  `filter_reference` live in `workspace_tests/`.

## Semantics baseline

Drafts fetched 2026-11-25 (`drafts.csswg.org`), pinned by date and first 16
hex digits of the HTML SHA-256:

| Spec | Draft | sha256 | Used for |
|---|---|---|---|
| Filter Effects 1 | ED 22 Sep 2026 | 8fc42807352d16f5 | §5 property, §6 functions, §9 primitives, §13 equivalents, §14 interpolation |
| Filter Effects 2 | FPWD 18 Nov 2026 | 9cacf81ae9729669 | §2 backdrop-filter, mirror edges; §3 Backdrop Root |
| Compositing and Blending 1 | ED 8 Oct 2026 | 8ed4535a391cceec | §3.1 order, isolated groups |
| CSS Transforms 2 | ED 30 Nov 2025 | 3b368599d8a2ab23 | §7.1 grouping properties (a filter flattens) |
| Web Animations 1 | ED 11 Nov 2026 | a0dce94fd3139a12 | shadow-list interpolation |
| CSS Color 4 | ED 23 Nov 2026 | 75c9fe300638596b | drop-shadow colour interpolation |

Readings (INTERP), extensions (EXT) and departures (DEPART):

| # | Kind | What |
|---|---|---|
| F1 | INTERP | "sRGB" is CSS Filter Effects' premultiplied encoded-sRGB working space on both backends. |
| F3 | INTERP | Clamped after each function (§9.1); colour matrix stages fuse only where provably exact. |
| F4 | INTERP | `hue-rotate` uses §9.6's matrix coefficients (Chromium agrees), not the prose example. |
| F6 | INTERP | A true Gaussian (§9.14's text) on box texels, not a three-box approximation. |
| F8 | INTERP | Amounts above 1 for `grayscale`/`invert`/`opacity`/`sepia` clamp before interpolation. |
| F9 | INTERP | A layer's rounded corners are an overflow clip cut before its filter: a drop shadow follows the rounding. |
| F10 | DEPART | No `currentcolor`: a shadow's colour is explicit. |
| F11 | INTERP | A backdrop is filtered in the pane's own grid; mirror edges follow its local border box. |
| F12 | DEPART | Content outside every luminate layer is no backdrop; the outermost layer is the window's backdrop root. |
| F13 | EXT | Warp and morph groups are backdrop roots. |
| F15 | EXT | `BackdropEdge::Surrounding` and `Backdrop::of(source)` (named source, as `frosted` reads). |
| F16 | DEPART | Non-corresponding filter lists switch on the discrete timeline (`Discrete`). |

## Texel model, Gaussian kernel, and accuracy bound

A texel represents the average over its unit square. A blur convolves that
piecewise-constant image with a true Gaussian of standard deviation σ and
averages over each output texel square: per axis, the weight of texel `s` for
output `x` is `∫ tent(u) G_σ(s − x − u) du` (σ = 0 is the identity; discrete
variance is `σ² + 1/6`). Outside finite input support is transparent
(`edgeMode="none"`).

Wide blurs run on reduced grids: `log₂ d` halvings by `[1, 3, 3, 1]/8`, a
reduced Gaussian, and cubic B-spline reconstruction (evaluated analytically in
WGSL and Rust), accounting for the added variance so the requested σ is
preserved. Reduction level is chosen per blur from the downstream chain's
amplification, with no cap on σ.

Error bounds are reported per intermediate storage precision
(`IntermediatePrecision`):

- **`IntermediatePrecision::Float32`** (`Plan::error_bound()` /
  `Plan::meets_budget()`, equivalent to
  `Plan::error_bound_for(IntermediatePrecision::Float32)`): models the software
  CPU executor (`Plan::run`, `Plan::run_mirrored`, `tiny-skia`), which retains
  `f32` intermediates between passes and uses pairwise summation.
- **`IntermediatePrecision::Float16`**
  (`Plan::error_bound_for(IntermediatePrecision::Float16)` /
  `Plan::meets_budget_for(IntermediatePrecision::Float16)`): models the `wgpu`
  pipeline (`Rgba16Float` / `R16Float` intermediates, WGSL sequential sums,
  2.5 ULP division, and analytic B-spline weights), adding IEEE-754 binary16
  storage quantisation (`2⁻¹¹·|x| + 2⁻¹⁴`) at `fs_load` and after every
  intermediate pass write (each matrix, halving, tap, reconstruction,
  line-mean, and shadow pass). Callers can query the active backend's precision
  directly via `Backend::filter_precision()` or
  `TextureRenderer::filter_precision()`.

## Working space and GPU execution (`effect/gpu.rs`, `shader/effect.wgsl`)

Both backends evaluate CSS filters in premultiplied encoded-sRGB working
values, matching Filter Effects 1 §5:

- **Software (`tiny-skia`):** cache pixmaps already hold premultiplied
  encoded-sRGB BGRA8 bytes; `effect::run_software` / `run_software_streamed`
  decode to `f32`, run `Plan::run` / `Plan::run_mirrored`, and round once on
  store.
- **GPU (`wgpu`):** `CACHE_FORMAT` is `Rgba8UnormSrgb` by default (linear
  light when `GAMMA_CORRECTION` is enabled) or `Rgba8Unorm` under
  `iced/web-colors`. When `FLAG_GAMMA` is set, `fs_load` converts
  hardware-decoded linear premultiplied texels analytically (IEC 61966-2-1)
  into premultiplied encoded-sRGB `Rgba16Float` intermediates, and `fs_store`
  converts analytically back to linear premultiplied values for the sRGB
  target. Under `iced/web-colors` (`FLAG_GAMMA` clear), load and store pass
  encoded values directly.
- **Intermediates & pooling:** 4-channel filter passes use `Rgba16Float`
  intermediates; drop-shadow alpha blurs use single-channel `R16Float`
  intermediates (`PASS_TAPS_R`, `PASS_HALVE_R`, `PASS_RECONSTRUCT_R`), cutting
  memory bandwidth by 4×. Half-float quantisation across these intermediates is
  accounted for by `Plan::error_bound_for(IntermediatePrecision::Float16)` and
  `Plan::meets_budget_for(IntermediatePrecision::Float16)`. Intermediate
  textures are reused from a bucketed pool (`Tex`), with shader reads bounded
  to logical `Params::src_size`.
- **Standard FMA arithmetic:** `shader/effect.wgsl` is a single static WGSL
  module using ordinary hardware floating-point / FMA instructions (no
  bitwise compiler-defeating guards, no software integer division, no
  per-chain shader code generation).

## Where filters apply

`Layer::filter` filters the layer and its members as one group in local space
after its rounded corners (an overflow clip) and before its opacity and
transform (Filter Effects 1 §5, Compositing §3.1). The picture is filtered at
full resolution and reduced for minified composites; minified layers retain
only the reduced level once the full-resolution texture goes unused (unless a
glass pane is actively reading it).

Past one texture (tiled layers or oversized extents), filters run in bounded
output chunks on one logical lattice (`draw_filtered_windowed`), reading only
the intersection of the plan's reach with finite source support through a
bounded resident set of immutable windows. Global phase/reduction anchors
keep chunked output seam-free. A supported `TextureRenderer` must fit at
least 5×5 texels (one output texel plus a 2-texel reconstruction gutter on
each side).

The filtered texture's stamp (`Node::filtered_version`) tracks only inputs
that affect the filtered pixels (content version, members, filter list,
region, corners, scale), so a pure transform or opacity change never re-runs
the filter.

## Backdrop filters, type-safe `Backdrop`, and snapshots

- **Type-safe configuration (`effect/mod.rs`):**
  - `Backdrop::root()` returns `RootBackdrop`, exposing only `.edge(...)`
    (default `BackdropEdge::Mirror`; `BackdropEdge::Surrounding` reads past
    the border box). Source-only `.mapping(...)` and `.publisher(...)` are
    compile-time errors on `RootBackdrop`.
  - `Backdrop::of(source)` returns `NamedBackdrop`, exposing `.edge(...)`
    (default `BackdropEdge::Surrounding`), `.mapping(...)` (`SourceMapping`),
    and `.publisher(...)` (`Publisher`).
- **Backdrop roots:** `Backdrop::root()` reads what is painted behind the
  layer from its nearest backdrop root (opacity < 1, filter, backdrop filter,
  warp, morph; otherwise the outermost layer), down to the layer in paint
  order (`render_prefix`), mapped into the layer's own grid, filtered, cut by
  its corners, and drawn under its content.
- **3D context flattening (D16, D18):** any `preserve-3d` layer with a
  non-`none` `filter` or `backdrop-filter` (identities such as `invert(0)` or
  `blur(0)` included) has a used `transform-style` of `flat`, matching CSS
  Transforms 2 §7.1 and browser behaviour. Within a 3D rendering context, a
  participating plane's backdrop filter reads what is ordered before each BSP
  piece (`context_with_backdrops` / `glass_graph`).
- **Source-owned immutable snapshots & cross-window publication:**
  `Backdrop::of(source)` and `frosted(source)` read the source's immutable
  frame-boundary snapshot (`SnapshotStore`), owned by the renderer's texture
  store and shared across every reader in that frame regardless of draw order.
  Before a source completes its first frame, readers draw transparent and
  request the next frame; a removed source closes cleanly at frame `N + 1`.
  Past one texture, snapshots are stored in copy-on-write 512×512 tiles
  (`SNAPSHOT_TILE`) recorded in a shared logical grid (`record_in_grid`).
  Cross-window reads wrap the publishing window in `publishing(publisher, ..)`
  and configure `.publisher(..)` + `.mapping(..)` on the reader; independent
  compositors share a `PublicationScope` and wire `scope.wakes()`.
- **Feedback settling:** a named read whose source encloses the pane reads
  the previous frame's snapshot (a deliberate one-frame delay) and requests
  frames until consecutive snapshots compare identical (`compare_textures`,
  async `shader/change.wgsl` on wgpu) with unchanged structured inputs.
- **Canonical glass:** `frosted(source)` and `Backdrop::of` share the
  canonical device-lattice filtering order and cache derivatives per
  `(source, chain, kernel, device scale)` so moving, resizing, or fading a
  pane within its cached derivative costs only a composite.

## Animation (`animate/src/filter/motion.rs`)

`FilterList` implements `Target`: `Motion::to` / `Motion::to_with` (passing
`FilterAnimation { shadow_colors, discrete }`) animates lists function by
function where one's kinds are a prefix of the other's (padding missing
functions with identities, dropping settled identities cleanly), keeping
spring velocity per leaf. Non-corresponding lists switch on `Discrete`.

## Tests

- Unit tests in `animate/src/filter/` (colour matrices, fusion, kernel
  weights, variance preservation, error bounds, structured motion).
- `animate/tests/filter_browser_vectors.rs`: Chromium/Firefox comparison
  vectors.
- `texture_cache/tests/filters.rs`, `filter_tiles.rs`, `backdrop.rs`,
  `backdrop_3d.rs`, `backdrop_flattens.rs`, `backdrop_equivalence.rs`,
  `frosted.rs`, `frosted_compat.rs`, `glass_cache.rs`, `glass_reach.rs`,
  `glass_order.rs`, `named_group.rs`, `cross_scene.rs`, `snapshot_tiles.rs`,
  `feedback_lifetime.rs`: CPU and wgpu integration suites.
- `workspace_tests/`: independent `f64` reference tests against
  `filter_reference`.
