# Filter effects

CSS `filter` and `backdrop-filter` on `Layer`s on both backends, plus the
`frosted` glass pane sharing the same Gaussian kernel and filter executor.

## Current architecture

- **`animate/src/filter/`:** the authored values, public as
  `iced_animate::filter`:
  - `mod.rs`: `Filter`, `FilterList`, `DropShadow`, omitted arguments,
    identities, clamps, bitwise program identity (`exact_eq`, `hash_exact`;
    `-0.0` and `0.0` differ) and `Interpolate` for `FilterList`.
  - `motion.rs`: structured spring/ease animation (`FilterAnimation`,
    `Target` for `FilterList` through `Motion::to` / `Motion::to_with`).
- **`texture_cache/src/effect/`:** the executor and what a layer brings to
  it. The executor modules are `#[doc(hidden)]` internals, not public API:
  - `matrix.rs`: Filter Effects 1 colour matrices (§9.6, §9.7), range
    analysis and exact fusion.
  - `kernel.rs`: the Gaussian both backends blur with: box-texel weights
    computed in `f64`, reduced grids, and two accuracy levels
    (`Accuracy::Standard`, `Accuracy::Fine`). σ is clamped to `MAX_SIGMA`
    (10⁶ texels) and offsets to `MAX_SHIFT` (10⁷).
  - `chain.rs`: a filter list resolved for one texel grid (`Plan`): passes,
    output extent, input reach, damage, and whether the GPU needs `f32`
    intermediates (`Plan::precise`). Plans are cached per (list, scale).
  - `run.rs` (+ `run/stream.rs`): the `f32` CPU executor (`Plan::run`,
    `Plan::run_mirrored`, one streamed executor for windows past one
    texture), used by the software backend.
  - `mod.rs`: `FilterJob` (offset, size, pre-filter rounded corners, mirror
    box, lattice anchor), `FrostPlan`, the type-safe `Backdrop` /
    `RootBackdrop` / `NamedBackdrop` and `BackdropEdge`, and the analytic
    IEC 61966-2-1 sRGB conversions between cache texels and the working
    space.
  - `mapping.rs`: backdrop placement and cross-window publisher identity
    (`SourceMapping`, `Mapping`, `Anchor`, `Fit`, `FitAlign`, `Publisher`,
    `DesktopOrigins`).
  - `gpu.rs` + the static `shader/effect.wgsl`: one WGSL module with twelve
    fragment entry points (`fs_load`, `fs_matrix`, `fs_taps`, `fs_halve`,
    `fs_reconstruct`, `fs_line`, `fs_broadcast`, `fs_taps_r`, `fs_halve_r`,
    `fs_reconstruct_r`, `fs_shadow`, `fs_store`) that mirrors the CPU
    executor step for step. Parameters come from one uniform ring per run
    (no storage buffer), and nothing in a run waits on the GPU.
- **`texture_cache/src/node/`, `glass_graph.rs`, `publication.rs`:**
  scene-level filter execution (windowed and chunked past one texture),
  backdrop prefixes, source-owned frame-boundary snapshots, copy-on-write
  snapshot tiles, cross-window publication, feedback settling and 3D
  context flattening.
- **`filter_reference/`:** an independent `f64` implementation from the CSS
  specs. The tests that use it live in the unpublished `workspace_tests`
  crate.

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

| Kind | What |
|---|---|
| INTERP | "sRGB" is CSS Filter Effects' premultiplied encoded-sRGB working space on both backends. |
| INTERP | Clamped after each function (§9.1); colour matrix stages fuse only where that is exact. |
| INTERP | `hue-rotate` uses §9.6's matrix coefficients (Chromium agrees), not the prose example. |
| INTERP | A true Gaussian (§9.14's text) on box texels, not a three-box approximation. |
| INTERP | Amounts above 1 for `grayscale`/`invert`/`opacity`/`sepia` clamp before interpolation. |
| INTERP | A layer's rounded corners are an overflow clip cut before its filter: a drop shadow follows the rounding. |
| DEPART | No `currentcolor`: a shadow's colour is explicit. |
| INTERP | A backdrop is filtered in the pane's own grid. Mirror edges follow the pane's border box, not the part a clip leaves visible (the clip cuts only the result); for a pane that is not axis-aligned on screen, the box is the screen-space bounding box of its border box. |
| EXT | Warp and morph groups are backdrop roots (they cannot be read through member by member). |
| EXT | `BackdropEdge::Surrounding`, and `Backdrop::of(source)` (a named source, as `frosted` reads). |
| INTERP | Non-corresponding filter lists switch once, by CSS's 50% rule (at progress ½ of an ease, at half of a spring's perceptual duration). |
| DEPART | `DropShadow::offset` is a pixel `Vector`, as iced's `Shadow`; the blur length (`with_blur`) is the standard deviation σ. A box- or text-shadow blur radius r is σ = r / 2. |

## Texel model, Gaussian kernel and accuracy

A texel represents the average over its unit square. A blur convolves that
piecewise-constant image with a true Gaussian of standard deviation σ and
averages over each output texel square: per axis, the weight of texel `s` for
output `x` is `∫ tent(u) G_σ(s − x − u) du` (σ = 0 is the identity; the
discrete variance is `σ² + 1/6`). Outside the finite input support is
transparent (`edgeMode="none"`).

Wide blurs run on reduced grids: `log₂ d` halvings by `[1, 3, 3, 1]/8`, a
reduced Gaussian, and cubic B-spline reconstruction (evaluated analytically in
WGSL and Rust), with the added variance accounted for so the requested σ is
kept.

**Accuracy policy.** A blur runs at `Accuracy::Standard` unless the matrices
after it amplify its error by more than 2, then at `Accuracy::Fine`.
`Accuracy::estimate` is a measured estimate, not a guarantee; the policy is
checked against `filter_reference` by the `filters::chains` tests in
`workspace_tests`. CPU sums run sequentially in the shader's order, so both
backends add the same terms in the same order.

## Working space and GPU execution

Both backends evaluate CSS filters in premultiplied encoded-sRGB working
values (Filter Effects 1 §5):

- **Software (`tiny-skia`):** cache pixmaps hold premultiplied encoded-sRGB
  bytes; the executor decodes them to `f32`, runs the plan and rounds once
  on store.
- **GPU (`wgpu`):** `CACHE_FORMAT` is `Rgba8UnormSrgb` by default (linear
  light) or `Rgba8Unorm` under `iced/web-colors`. In linear light `fs_load`
  converts the hardware-decoded premultiplied texels analytically into the
  working space and `fs_store` converts back; under `web-colors` both pass
  encoded values through.
- **Intermediates:** 4-channel passes use `Rgba16Float`, drop-shadow alpha
  blurs single-channel `R16Float`, from a bucketed pool. A precise plan (a
  `Fine` blur, a chain that amplifies its stored input more than 8 times,
  or more than 16 passes) uses `Rgba32Float` / `R32Float` where the device
  can render to them. The wgpu GL backend cannot; it keeps `Rgba16Float`
  for those plans too, with wider stated tolerances in the tests.
- **Past the texture limit:** filters whose intermediates exceed the texture
  limit — mirrored (backdrop) filters included, using bounded windowed
  reductions — run on the GPU in lattice-anchored tiles whenever a tile side
  of at least 64 texels fits. Only when no tile side ≥ 64 fits (for instance,
  when a blur's reach itself exceeds the limit or a mirrored-mean blur spans a
  box wider than the limit) does execution fall back to the bounded streaming
  CPU executor (see `docs/known-issues.md`).

## Where filters apply

`Layer::filter` filters the layer and its members as one group in local space
after its rounded corners (an overflow clip) and before its opacity and
transform (Filter Effects 1 §5, Compositing §3.1). The picture is filtered at
full resolution and reduced for minified composites; a minified layer keeps
only the reduced level once the full-resolution texture goes unused (unless a
glass pane is reading it).

Past one texture (tiled layers or oversized extents), filters run in bounded
output chunks on one logical lattice, reading only the intersection of the
plan's reach with the finite source support through a bounded set of
immutable windows. Global phase and reduction anchors keep chunked output
seam-free.

The filtered texture's stamp tracks only inputs that change the filtered
pixels (content version, members, filter list, region, corners, scale), so a
pure transform or opacity change never re-runs the filter.

## Backdrop filters and snapshots

- **Type-safe configuration (`effect/mod.rs`):**
  - `Backdrop::root()` returns a `RootBackdrop` with only `.edge(..)`
    (default `BackdropEdge::Mirror`; `BackdropEdge::Surrounding` reads past
    the border box). `.mapping(..)` and `.publisher(..)` do not compile on
    it.
  - `Backdrop::of(source)` returns a `NamedBackdrop` with `.edge(..)`
    (default `BackdropEdge::Surrounding`), `.mapping(..)` (`SourceMapping`)
    and `.publisher(..)` (`Publisher`).
- **Backdrop roots:** `Backdrop::root()` reads what is painted behind the
  layer from its nearest backdrop root down to the layer, in paint order,
  mapped into the layer's grid, filtered, cut by its corners and drawn under
  its content. A backdrop root is a layer with an opacity below one, a
  filter, a backdrop filter (identities such as `blur(0)` included), a warp
  or a morph, or the window. Corners are not a backdrop root, as in CSS.
  With no backdrop root above a pane, its backdrop is everything painted in
  the window before it, the window's clear colour and stock iced content
  included, as a page's canvas background is in a browser. So a
  `drop-shadow` backdrop filter over an opaque clear shows no shadow: it
  lies behind the clear.
- **Root backdrops are not cached across frames;** they are filtered again
  on every drawn frame. Named and prepared backdrops are cached, and each
  pane keeps its previous filtered version too, so toggling a pane back (to
  its previous blur, say) does not filter again.
- **A pane that cannot be prepared** (over the per-pane reader budget of
  512 MiB, or an invalid filter) draws its own content over a transparent
  backdrop and logs a warning. Only if that also fails is it left out,
  logged as an error.
- **Glass in 3D.** A filter or backdrop filter other than `none` gives a
  `preserve-3d` layer a used `transform-style` of `flat` (its members are
  drawn into its plane). `backdrop-filter` is not a grouping property for
  the layer itself (CSS Transforms 2 §7.1): a glass plane takes part in its
  parent's 3D context as one plane. Each glass plane gets one backdrop:
  what lies behind it (by depth inside a 3D context, by painting order
  outside one), over what was painted before the run. Glass planes are
  evaluated in dependency order. When glass planes are each partly behind
  the other (a cycle), the cycle is broken by painting order: the
  earlier-painted plane is evaluated first and does not see the later ones;
  the later ones see it filtered.
- **Source-owned snapshots and cross-window publication:**
  `Backdrop::of(source)` and `frosted(source)` read the source's immutable
  frame-boundary snapshot, owned by the renderer's texture store and shared
  by every reader of that frame whatever their draw order. Such a read shows
  the source's content as of the previous frame boundary (its placement is
  current). Before a source completes its first frame, readers draw
  transparent and ask for the next frame; a removed source closes at frame
  `N + 1`. Past one texture, snapshots are stored in copy-on-write 512×512
  tiles recorded in a shared logical grid. Cross-window reads wrap the
  publishing window in `publishing(publisher, ..)` and set `.publisher(..)`
  and `.mapping(..)` on the reader; independent compositors share a
  `PublicationScope`.
- **Feedback settling:** a named read whose source encloses the pane reads
  the previous frame's snapshot (a deliberate one-frame delay) and asks for
  frames until consecutive snapshots compare identical (on wgpu with
  `shader/change.wgsl`) with unchanged inputs.

## Animation

`FilterList` implements `Target` and `Interpolate`. `Motion::to` /
`Motion::to_with` (with `FilterAnimation { shadow_colors }`) animates lists
function by function where one's kinds are a prefix of the other's: missing
functions are padded with their identities, settled identities are removed
exactly, and each number keeps its own spring velocity. Lists that do not
correspond switch once by CSS's 50% rule. `Interpolate::interpolate` is the
same blend as a pure function of a progress (drop-shadow colours in
`InterpolateContext::colors`' space).

## Tests

- Unit tests in `animate/src/filter/` (values, identities, structured
  motion) and in `texture_cache/src/effect/` (colour matrices, fusion,
  kernel weights, variance, executor bit-identity, GPU pipeline).
- Chromium/Firefox comparison vectors (`filters::browser_vectors` in
  `iced_texture_cache`).
- `iced_texture_cache`'s integration suites for filters, filter tiles,
  backdrops (3D, flattening, equivalence, minified, rest), frosted glass,
  glass caching, reach, order and tiles, named groups, cross-scene reads,
  snapshot tiles and feedback, on tiny-skia and (ignored without an
  adapter) on wgpu.
- `workspace_tests`: the independent `f64` reference tests against
  `filter_reference` (`filters::{reference, chains, end_to_end}`,
  `backdrop::{reads, frosted_compat, named_group}`).
