# Filter effects

CSS `filter` and `backdrop-filter` on layers, on both backends, and the
pane of glass (`frosted`) on the same kernel.

- `animate/src/filter/`: backend-free arithmetic, public as
  `iced_animate::filter`.
  - `mod.rs`: the authored values (`Filter`, `FilterList`, `DropShadow`),
    omitted arguments, identities, clamps.
  - `matrix.rs`: Filter Effects 1's colour matrices (§9.6, §9.7), their
    range analysis and exact fusion.
  - `kernel.rs`: the one Gaussian kernel both backends use: box-texel
    weights computed in `f64`, reduced grids with a measured bound
    (`Accuracy`), any σ.
  - `chain.rs`: a list resolved into passes (`Plan`), extents, reach
    (`input_for`), damage and the plan's `error_bound()`.
  - `run.rs`: the `f32` executor (`Plan::run`, `Plan::run_mirrored`), which
    the software backend draws with and the shader mirrors.
  - `motion.rs`: structured animation of lists.
- `texture_cache/src/effect/`: what a layer brings — the job a backend runs
  (`FilterJob`: offset, size, corners cut before the filter, mirror box),
  `Backdrop`/`BackdropEdge`, the glass plan (`FrostPlan`); `gpu.rs` and
  `shader/effect.wgsl` run the plan step for step on wgpu.
- `texture_cache/src/node.rs`: where filters apply in the retained scene —
  `draw_filtered` (and `draw_filtered_windowed` past one texture),
  `prepare_backdrop` and `render_prefix` (the backdrop root's paint-order
  prefix), `context_with_backdrops` (3D).
- `filter_reference/`: an independent `f64` implementation from the spec
  text, tests only.

## Semantics baseline

Drafts fetched 2026-11-25 (drafts.csswg.org), pinned by date and the
SHA-256 of the fetched HTML (first 16 hex digits):

| Spec | Draft | sha256 | Used for |
|---|---|---|---|
| Filter Effects 1 | ED 22 Sep 2026 | 8fc42807352d16f5 | §5 the property, §6 functions, §9 primitives, §13 equivalents, §14 interpolation |
| Filter Effects 2 | FPWD 18 Nov 2026 | 9cacf81ae9729669 | §2 backdrop-filter, mirror edges; §3 Backdrop Root (no WG consensus yet) |
| Compositing and Blending 1 | ED 8 Oct 2026 | 8ed4535a391cceec | §3.1 order, isolated groups |
| CSS Transforms 2 | ED 30 Nov 2025 | 3b368599d8a2ab23 | §7.1 grouping properties (a filter flattens) |
| Web Animations 1 | ED 11 Nov 2026 | a0dce94fd3139a12 | shadow-list interpolation |
| CSS Color 4 | ED 23 Nov 2026 | 75c9fe300638596b | drop-shadow colour interpolation |

Browsers measured: Chromium 158 (software path) and Firefox 160, headless.

Readings (INTERP), extensions (EXT) and departures (DEPART):

| # | Kind | What |
|---|---|---|
| F1 | INTERP | "sRGB" is the encoded values luminate stores (premultiplied after encoding); both backends filter encoded values. |
| F3 | INTERP | Clamped after each function (§9.1); stages are fused only where provably exact; intermediates `f32` (`Rgba32Float` on wgpu). |
| F4 | INTERP | hue-rotate uses §9.6's matrix coefficients (Chromium agrees), not the prose example. |
| F6 | INTERP | A true Gaussian (§9.14's text) on box texels, not the three-box approximation browsers use (Q4). |
| F8 | INTERP | Amounts above 1 for grayscale/invert/opacity/sepia clamp before interpolation (both browsers). |
| F9 | INTERP | A layer's corners are an overflow clip, cut before its filter: a shadow follows the rounding. |
| F10 | DEPART | No `currentcolor`: a shadow's colour is explicit. |
| F11 | INTERP | A backdrop is filtered in the pane's own grid (lengths are local, as Chromium scales σ with the pane); mirror edges are its local border box. |
| F12 | DEPART | Content outside every luminate layer is no backdrop; the outermost layer is the window's backdrop root. |
| F13 | EXT | Warp and morph groups are backdrop roots. |
| F15 | EXT | `BackdropEdge::Surrounding` and `Backdrop::of(source)` (a named source, as `frosted` reads). |
| F16 | DEPART | A list that does not correspond switches on item 3's discrete timeline. |

## The texel model and the kernel

A texel is the average of the picture over its square. A blur convolves
that piecewise-constant picture with the Gaussian of the requested σ, and
each output texel averages the result over its own square: per axis the
weight of texel `s` for output `x` is `∫ tent(u) G_σ(s − x − u) du`. σ = 0
is the identity; a fractional offset at σ = 0 is linear interpolation;
the discrete variance is `σ² + 1/6`.

Wide blurs run on reduced grids: `log₂ d` halvings by `[1, 3, 3, 1]/8`, a
reduced Gaussian, and cubic B-spline reconstruction (phase-independent
moments), with every added variance accounted so the requested σ is kept.
The reduction is chosen per blur from the error it may add (its gain after
it, `Plan::error_bound`); its levels' worst cases over all inputs were
measured (Standard 0.233 steps, Fine 0.096, Finer 0.028, Finest 0.0035,
exact d = 1 2.6e-12). There is no cap on σ: past `2⁶²` the table is cut
where no two texels can reach, without renormalisation. Outside the input
is transparent (`edgeMode="none"`): a blur spreads and attenuates.

## Arithmetic and the error bound (D1)

**The promise.** `Plan::error_bound()` is the most any channel of any
texel (the ∞-norm) can differ from the exact chain (`filter_reference`'s
untruncated Gaussian in `f64`, every function clamped), before the final
rounding to bytes, for input decoded from bytes. The plan keeps the
accuracy guarantee — the stored result within one step of the exact
chain, half for the error and half for the rounding — exactly when
`Plan::meets_budget()`, that is when the bound is within `ERROR_BUDGET`
(half a step). When it is not (an extreme σ before an extreme gain, say
`blur(1e6px) brightness(1e6)`), the plan still draws its most exact
bounded levels, but rejects the guarantee: `meets_budget()` is false and
only `error_bound()` is promised (it is also logged; the log is not the
answer, the API is).

**Sums.** Every weighted sum — a blur's taps, a halving's four, the
B-spline's four, a mirrored box's mean — is a balanced pairwise tree,
the same on both backends: `iced_animate::filter::Pairwise` and
`texture_cache/src/shader/pairwise.wgsl` (terms `2i` and `2i + 1` first,
an odd one carried up). A term passes through at most `⌈log₂ n⌉`
additions, so a sum of `n` terms rounds within `γ_{⌈log₂ n⌉+1}` (the
products included) of its terms' magnitudes, against a sequential sum's
`γ_n`. The tree is tested bit for bit against a literal level-by-level
tree, and its depth counted there (`pairwise_sums_are_the_balanced_tree`).

**The same rounding on the GPU.** WGSL promises no IEEE strictness, so
matching source is not matching evaluation; the shader keeps its
arithmetic from the compiler:
- every product entering a sum, and every partial sum, passes through
  `guard` (its bits XOR a uniform that is always 0): no fused multiply-add,
  no reassociation;
- a matrix row is summed left to right as the executor sums it, each
  product and partial guarded (`matrix_row`); a shadow's
  `(colour·s)·(1 − a)` is grouped as the executor groups it, each product
  guarded; the store's `v·255` is guarded before `+ 0.5`;
- the unpremultiplying division is `divide`: the significands' quotient
  by integer long division, rounded to nearest even — what IEEE division
  gives — because WGSL's `/` is only within 2.5 ULP. Zero, subnormal,
  infinite or NaN operands, and quotients past the normal range, take
  WGSL's `/`. An adapter may flush subnormals anyway, so a premultiplied
  channel below `2⁻¹²⁶` is the one place the backends may differ.

Verified per adapter (RTX 3050, Iris Xe, llvmpipe; all Vulkan):
- `tests/filter_parity.rs` runs the real fragment shaders on `f32` input
  and reads back the last `Rgba32Float` intermediate before the store:
  bit for bit equal to `Plan::run` / `run_mirrored`, on 10 plans × 4
  adversarial inputs, on all three adapters. Before D1 (sequential sums,
  plain WGSL), RTX 3050 and Iris Xe differed in up to 9 200 of 10 000
  texels per plan (llvmpipe: none). With the tree but the guards disabled,
  they still differed in the matrix and shadow passes (and Iris Xe in the
  gain-900 chain). With the guards but WGSL's `/`, the matrix passes still
  differed.
- `tests/pairwise_sum.rs`, a compute shader built from the same source:
  the guarded tree, `divide` and `matrix_row` equal the CPU bit for bit.
  Reported for the plain forms: WGSL's `/` differs from IEEE on 1 286 of
  4 096 quotients on the RTX 3050 and 1 251 on the Iris Xe (up to 2 ulp),
  0 on llvmpipe. In compute, no adapter contracted or reassociated the plain
  sums or rows; the contraction shows in the fragment stage (above). A
  compute shader is evidence, not proof; `filter_parity.rs` is the proof
  for the shaders themselves.

**The bound, propagated forward.** From the decoded input (error `6u`,
`u = 2⁻²⁴`: the division by 255, WGSL's within 2.5 ULP on the sRGB path,
and the corner cut; magnitude 1), each pass maps its input's error `e` to
its output's:
- a weighted sum of `n` terms with weight mass `W` (the `f64` sum of its
  `f32` weights) and input magnitude `m`: `W·e + (γ_{⌈log₂ n⌉+1} + u)·W·(m
  + e) + 2n·2⁻¹²⁶`. The `u` is the weights' rounding to `f32`, counted
  again though the levels' bounds include it; `2n·2⁻¹²⁶` is a flush to zero
  of each product and partial. The magnitude becomes `W·m`.
- a blur axis: unreduced, its taps; reduced, its halvings (exact weights,
  mass 1), its reduced taps and the B-spline (mass at most `1 + 2u`,
  measured over phases); for a backdrop filter also the mirrored mean over
  at most `πσ/√(2·ln(1 + 4/b))` terms (where `mirrored_mean` can hold) —
  the larger of the paths. A blur is its two axes plus its level's bound,
  then clamped (magnitude 1).
- a drop shadow: `2e + e_s + e·e_s + 7u(1 + e)`, `e_s` its blurred alpha's
  error. The class audit found C5's "a shadow magnifies 2 times"
  undercounted: `out = in + c·s·(1 − a)` moves by `|Δin|(1 + c·s) + c(1 −
  a)|Δs|`, up to 3 (measured 2.98:
  `a_shadow_magnifies_its_input_error_three_times`).
- a matrix pass: `3·G·e` (C5: unpremultiply, the stages' gains `G`, each
  the largest absolute row sum of the linear part, premultiply), plus
  twice (colour and alpha) its own rounding — the division (`u`), each
  stage's row `(u + γ₅)·R` with `R` the absolute row sum *including the
  constant*, magnified by the later stages' gains, the fusion's slack and
  its `f64` rounding (`γ_{5k}` of the fused factors' norms) — plus the
  premultiply's `u`. The audit found the old `(5·stages + 4)·u·3·gain`
  undercounted: it ignored the rows' magnitudes and the gains of later
  stages in the same pass; three `contrast(10)` stages measure past it
  (`matrix_rounding_grows_with_row_magnitudes`).

**Amplification.** A chain's gain on an error is what this propagation
composes: blur 1 (its weight mass), shadow up to 3, matrix pass `3·Π` of
its stages' gains. For `blur(13px) brightness(30)` the gain after the blur
is `3·30 = 90`: the blur's error, ∞-norm, is magnified at most 90 times.

**Numbers** (scale 1, `FILTER_EVIDENCE=1`):

| Chain | Bound before D1 | Bound after | Measured after (worst, adversarial inputs) |
|---|---|---|---|
| `blur(13px) brightness(30)` (gain 90, Finest, 171 taps) | 0.873 steps (over budget) | 0.447 steps | 0.00004 steps (measured before D1: 0.00010) |
| `blur(20px) brightness(30) contrast(10)` (gain 900, exact level) | over budget | 0.484 steps | 0.00024 steps |
| `blur(1e6px) brightness(1e6)` | over budget | over budget: `meets_budget()` false | — |

The measured errors are far below the bounds: the bounds are worst cases
over every input and every rounding, and the level bounds (0.405 of the
0.447 above) dominate. Adversarial inputs (`high_gains_after_blurs_…`):
values a gain keeps in range, so no clamp hides an error — a constant,
noise, stripes and translucent noise — against the independent `f64`
reference. Kahan summation was not needed.

## Where filters apply

`Layer::filter` filters the layer and its members as one group, in its
local space, after its corners (an overflow clip) and before its opacity
and transform (Filter Effects 1 §5, Compositing §3.1). The picture is
filtered at full resolution, then reduced for a minified composite (Q6).
Past one texture (in tiles, a group past one surface, an extent past the
device limit) it is filtered in bounded output parts in one logical
lattice. Each part reads only the intersection of the plan's reach with
finite source support; when that input is itself past the limit it is
consumed through a bounded resident set of immutable windows rather than a
hidden whole-source image. Global phase/reduction anchors and half-open
ownership make the parts the same picture as one texture
(`tests/filter_tiles.rs`, `tests/frosted.rs`). A supported filter backend
must fit the smallest exact output window, 5×5 texels (one owned texel plus
two reconstruction texels on each side); smaller simulated limits are an
unsupported capability, never an ordinary large-source fallback.

The filtered texture is kept while its stamp holds: what the filter's
output depends on (D102, `Node::filtered_version`): the layer's content
version (its version less the changes of where and how it is composited —
its transform, opacity, clip, the placement its members are carried by —
its backdrop included) with its members' full versions (where each lies
in the group is its picture), which texture it filtered, the chain, the
region and what it shows, the corners and the scale. A layer that reads a
named source through its placement keeps its full version. For a group,
the surface is recorded by its full version, so a change of the group's
own placement leaves the filtered texture current while the (unread)
surface would be recorded again. The surface is therefore recorded only when the
filter runs again: while the filtered texture is reused nothing reads the
surface, which is freed after a frame, and recording it again regardless
was a re-record every other frame at rest (takeover 5; it also recorded
the surface twice in a changed frame). A content change the layer is told
of, a member's, a filter change and a member's move each draw what a fresh
window draws (`a_filtered_group_records_once_and_follows_changes`); no
change the key misses was found.

Drawn minified, the layer composites only the reduced level, kept with the
level and the stamp it was reduced from. What needs the full-resolution
filtered texture (D88): drawing unminified, reducing to a level not kept,
and glass reading it (`note_flattened`). With none of those, the filter
does not run again and the full-resolution texture is let go (freed once a
frame passes unused): the reduced level stays a valid entry on its own.
Glass keeps it: while a pane's reads are recent (`FLATTENED_FRAMES`) it is
not evictable, and it is placed where compositing it would place it (a
minified layer composites only its level, so before D88 a pane over it
showed none of it); on a pane's first frame, if it was let go, it is made
again for the pane (`refilter_for_glass`, one run). Once glass is gone it is
freed again. Magnifying, or another level, makes it again if it was let go
(one run at the change). A transform change alone leaves the stamp as it
was (D102): no run when the full-resolution texture is held
(`a_transform_change_does_not_run_the_filter_again`).
(`tests/filters.rs` `a_minified_filtered_layer_keeps_only_its_reduced_level`:
filter runs per frame, the textures held, every frame against a fresh
window.)

In a 3D rendering context a filtered layer is still a plane of its
parent's context (a filter groups its own members, flattened into it),
filtered before projection: the plane shows its filtered picture over the
filter's extent, its corners cut before the filter, and is hit as its box
alone — a shadow is not hit (`tests/layers.rs`). In tiles it is filtered
in chunks as a layer drawn flat is, each chunk a piece of the plane: the
picture one texture gives (`tests/filter_tiles.rs`). Composition runs keep
the logical Reader, P and post-filter G as multipart stores when necessary;
the runs-off legacy context path retains its older logged limitations.

## Backdrop filter

`Layer::backdrop_filter` with `Backdrop::root()` (the default) reads what
is painted before the layer from its nearest backdrop root (opacity below
one, a filter, a backdrop filter, a warp, a morph; corners are not one):
the root's own plane without its effects, then its members in paint order
down to the layer (`render_prefix`). That backdrop is drawn into the
layer's own grid through the inverse of the layer's projection — for a
layer turned in 3D, the projection drawn, not its 4×4 inverse —, filtered
with mirrored edges at its border box (`BackdropEdge::Mirror`, CSS) or
read past it as far as the filter reads to draw the box (`Surrounding`:
captured over `FilterList::input_for` of the box, the input region, not
the output extent — a shadow cast right reads what lies left of the pane;
review r1 finding 5; every capture goes through `backdrop_rect`), cut by its
corners, drawn under its content; the layer's opacity applies to both. The
planning pass asks for the root's tiles behind the pane at the pane's
scale even where the root shows none of them (a minified root: verified
necessary, `tests/filter_tiles.rs`). Minified, the filtered backdrop is
reduced before it is composited.

What a backdrop is made from is versioned, not counted (`backdrop_stamp`):
along its path, each layer's version, its own texture by identity and
record count, the members painted before the pane, and the tiles of every
tiled layer on the path under the backdrop's reach, by key and generation.
Tile generations are unique across tiles and their lifetimes, so a tile
dropped and recorded again cannot repeat an earlier one. A group surface
tile that holds a pane hashes the pane's backdrop stamp (`surface_stamp`).
So a backdrop made while the tiles behind it were not all recorded (under
a morph's crop) is made again once they are, and the surface holding it
is recorded again (`tests/differential.rs`,
`a_backdrop_pane_in_a_tiled_group_follows_the_tiles_behind_it`: 162 steps
stale before the fix).

`Backdrop::of(source)` on a plain opaque layer under a rectangle, with
`Surrounding`, reads a named source as `frosted` does (byte for byte,
`tests/frosted_compat.rs`). Every other named read — `Mirror` (D5), a
group (opacity, corners, members), a filtered layer, a polygon clip (D6),
and a snapshot read glass cannot take — draws the source into the pane's
own grid (`capture_named`: the scene's maps for a source in the pane's
scene; the source's snapshot, D19, for a source of another scene or one
the pane feeds) and is then the root path above, which stays the
reference. D6's evidence (`tests/named_group.rs`): a group
(translucent content, a member, a `grayscale` filter, opacity 0.55)
reading a named source with opaque, translucent and transparent regions,
under a rotated, a skewed and an upright clip with the pane turned in it,
in the source's scene and another, against a reference composed in `f64`
from the source's own pixels by Filter Effects 2 §2.1's steps (each 8-bit
store rounding either way; edge pixels within the union over what they
read). Every pixel lies in it on the CPU, AMD and llvmpipe (interior
within 0.71, 1.29 and 0.71 steps of the exact value). Red with the clip
replaced by its bounds (the turned and skewed clips) and with the backdrop
composited outside the group (all six scenes).

**Precision contract (D57, decided 2026-11-30).** Every stored
intermediate — a layer's texture, a group surface, a tile, a snapshot, a
filter's output, glass's derivative — is 8-bit premultiplied and rounded
once, where it is made; higher precision lives only inside one operation
(the filter chain's `f32`, a resample's weights). An identity composite
(opacity 1, coverage 1, a whole-texel copy at unit scale onto a
transparent target) never rounds: `tests/backend.rs`
`an_identity_composite_never_rounds` on each backend, and on the software
backend `resample::tests::the_straight_alpha_round_trip_is_exact` (the
straight-alpha RGBA `iced_tiny_skia` premultiplies back, every `c ≤ a`).
A group's opacity applies once, in the composite reading its store. So a
group whose only content is one stored texture equals that texture
composited at its opacity: glass and the grid agree byte for byte at whole
positions (`tests/glass_reach.rs`).

When a group contains both the source and a member layer holding
`frosted`, the member records its glass into an 8-bit texture before the
group composites it over the source. A named backdrop on the member
itself blends at composition time. Moving the blend across that store
can change the final RGB rounding. At scale 1.25 with the source at
(20.25, 20.25), the full-frame regression accepts equality or the measured
RGBA pairs at one pixel on TinySkia and three on Intel ARL Vulkan. Each
pair has identical alpha and differs by one code in the affected RGB
channels. Every other pixel and each other scale and placement in the
fixture require equality on the same backend. llvmpipe matches throughout.

In the original D59 implementation, the
3D context stored four 8-bit premultiplied samples per pixel. The current context on both backends
weights the blends by visible region area and rounds at the pixel store.
Pixels with dense curved edges or many straight and depth cuts use bounded
joint sampling to estimate these areas. Every cache texture on wgpu has ONE format, `CACHE_FORMAT`
(`Rgba8UnormSrgb`), whatever the window presents to (D58, D60, takeover
33): recordings render through an `iced_wgpu` engine of that format (the
window's own when it presents to it, else a second one), the store's
pipelines (filter, reduce, hash, change) are built for it, and a 3D
context recorded into a cache stores its pixels in it; only the composite onto
the window (a composite, a context's blit, a gradient's blit) is built for
the window's format. `tests/cache_format.rs`: the same scene (translucent
quads, a translucent group at a fractional place, a filter chain, a
reduction, a live display list replayed into a recording, a 3D context
recorded into a cache) holds the same bytes, every cache `Rgba8UnormSrgb`,
under `Bgra8UnormSrgb`, `Rgba8UnormSrgb`, `Bgra8Unorm`, `Rgba8Unorm`,
`Rgb10a2Unorm` and `Rgba16Float` targets. Colour is gamma-correct (D60: no
`web-colors`, refused at compile time, D63). Each backend has ONE blending
space for everything it draws, flat and 3D alike (D62): wgpu blends in
linear light (sRGB-typed caches, the hardware's decode and encode), iced's
`tiny_skia` in encoded sRGB (stock iced 0.14 hands tiny-skia encoded
colours). Entering a 3D context must not change how translucent content
blends compared with the same backend's flat path. Exactness is within each
backend, at its own colour conversion, premultiplication, rounding and
storage boundaries; the backends differ for translucent colour by design,
and nothing here claims cross-backend byte equality (opaque content
removes the blending difference, not the differences of rasterisation,
sampling or colour conversion). **One blend on wgpu (D67, D61).** Every
composite and every 3D context blends by ONE operation in the shader
(`shader/blend.wgsl`), never by the hardware's fixed-function blend:
premultiplied source-over in linear light in integer arithmetic (2^24
units), alpha stored linear (nearest, ties up), each colour the nearest
sRGB-encoded byte (ties up) of those VALID at that stored alpha (D85, below);
a stored byte is read decoded exactly (the
hardware's sRGB decode snapped to its byte, then a table). The destination
is a GPU-local copy of the target taken just before the composite's own
pass. A context blends in linear light in each visibility region and
weights each result by its region's share of the pixel before storing it.
The contract (D70, narrowed): every blend luminate performs
— composites, contexts, gradients (shader and CPU-raster blit) — is this
one; iced's own quads, text, images and meshes still blend as iced blends
them (stock iced), and making those exact is remaining scope (it means
replacing iced's rendering paths). Every luminate primitive draws in
`Primitive::render`, in a layer of its own (call order kept), onto a
target with 8-bit sRGB storage and `COPY_SRC`: caches, and frames drawn in
the presentation format when it is such, else offscreen in `CACHE_FORMAT`
and converted at presentation (no hardware-blend fallback). An identity
composite (whole texels, unit scale, full opacity and coverage, a
transparent destination) stores its source's bytes unchanged (D72);
every other composite holds its source to a premultiplied colour in the
working space first. **One validity invariant (D85).** A stored texel of
8-bit sRGB storage is a premultiplied colour when its decoded colour does
not exceed its alpha, `decode(k/255) ≤ A/255`; the valid colour bytes at
alpha byte `A` are `0..=cap[A]` (`iced_animate::premultiplied::srgb_cap`,
the one definition, proved against exact integer arithmetic for every
pair). Every ARITHMETIC store — a blend, a context's area-weighted pixel, the
gradient quantiser, the filter boundary's store — rounds
its alpha first and stores, of the colours valid at that final alpha, the
one nearest the exact result (`srgb_store`: the nearest byte held at the
cap); the shaders read the same table (`blend.wgsl`'s `cap`, the gradient's
`CAPS`, the filter boundary table). A byte COPY (an identity composite, a
context's sample copy, the presentation conversion, texture copies) keeps
its bytes, valid or not, and a transparent fragment is never stored, so
nothing is clamped silently. Changes against the nearest store: one level
of colour, at the alphas whose cap lies below the nearest byte of the
alpha itself (124 of 256), where a result's colour reaches its alpha; a
colour at alpha 0 now stores 0. iced's own primitives are outside it
(D70). The mip reduction's sRGB path is not yet under it (D101).
**Filter boundary (D64).** The filter
executor's WORKING VALUES are premultiplied ENCODED `f32`, `(P/255,
A/255)` with `P/255 = encode(c)·α`: the software backend's cache bytes as
they are. wgpu's caches hold `(b, A)` with `decode(b/255) = c_lin·α`.
On interactive lavapipe a bounded, single-pass, unmirrored layer filter
reads its recorded cache once, runs the image executor, and uploads the
result to the ordinary retained layer texture. A cache hit reuses that
texture. The size bound accounts for source rows and target columns of
the separable intermediate. Hardware adapters, headless stores, mirrored
jobs, larger jobs and multi-pass plans retain the existing shader route.
Every wgpu filter path converts at the two boundaries through ONE table
(`effect/boundary.rs`, read by `effect.wgsl`'s `to_working` and
`to_cache`): a load un-premultiplies in linear light (straight colour
clamped to 1; `A = 0` holds no colour), encodes, premultiplies in encoded
values and rounds to the working byte, then divides by 255 as the CPU
does; a store rounds the result as the software backend stores it
(`P = round(255·p)`, `A = round(255·a)`, D57's one rounding), then
un-premultiplies in encoded values, decodes, premultiplies in linear light
and rounds to the cache byte (exact `f64`, half up, no value within 1e-9
of a half), the nearest VALID byte (D85); a load takes the cap byte (how
white is stored at that alpha) and anything past it as white. Proved
properties: both conversions are the identity at `A = 255`; a store then a
load gives back every `P ≤ A` but one (below), so load/store cycles hold
still after the first (exhaustive unit test). **Precision
contract (D74): the WORKING BYTE is the canonical stored intermediate on
both backends.** A stored filter result holds exactly the working byte's
precision — `A + 1` colours at alpha `A`, no more on wgpu than on the
software backend — and wgpu carries it into its cache one to one. Proved
exhaustively over every alpha byte and every valid working byte `P ≤ A`
(`effect::boundary` `the_working_byte_is_carried_one_to_one`, checked
directly, not by cycle stability): the store is injective (exactly
`A + 1` distinct cache bytes per alpha); encoding then decoding recovers
`P`, through the tables and through the executor's `f32` value (`P/255`,
then `round(255·p)`); every cache byte, stored or not, holds still from
its first load/store cycle, and a stored one at once; `A = 0` holds no
colour either way (an `f32` alpha that rounds to 0 drops its colour); a
load never yields `P > A`, every cache byte at or past the white byte
`to_cache(A, A)` loads as white, and a working byte past its alpha stores
as white. **D85's exception (question D100):** at 30 alpha bytes (144,
159, 164, ... 252, 254) the nearest valid byte of `A − 1` is already the
cap, white's own byte, so `A − 1` and `A` share it there (`A` colours) and
`A − 1` loads back as white: one working level next to white, at those
alphas only; the tests assert exactly that set, found independently.
Rounding once from the `f32` straight into the cache encoding
(finer at low alpha) would be a different intermediate representation on
both backends and is not done. Achievable CPU
parity: where the software backend's and wgpu's sources hold the same
working values (opaque content), wgpu's filter output is, byte for byte,
the software backend's output carried into wgpu's storage (alphas equal,
opaque texels equal) — `tests/filter_boundary.rs` on the adapter. It is
not byte equality of translucent cache texels: the first load of a wgpu
texel keeps only what an encoded-premultiplied byte can hold (at `A = 1`,
2 colours of the 14 the linear byte resolves). Filtering in linear light
would change the filters' meaning and is not done. Tests check each
backend against an independent reference in its own space
(`tests/space`), not the backends against each other.

**Glass covers the chain's reach (D13).** Glass's derivative of a source
is the source's flattened picture (members' overflow included, a CSS
filter's extent included) grown by the whole chain's output support:
`FrostPlan::grown` = `Plan::extent` of the source's texel rectangle, every
blur's support under the error budget, every shadow's offset and blur.
The filter runs over that rectangle (`FrostPlan::job_over`; reductions
anchored at the source's own corner, so it agrees texel for texel with a
derivative over any other rectangle), and the pane reads it through the
source's placement grown to it (`record::derivative_extent`:
`u = (x0 + u′·w′) / w`), so the projection's edge ramp lies where the chain
draws nothing. The pane's own shape and clip are applied separately, at
the composite. The derivative's validity is its source epoch, its extent
and origin (stored with it) and the chain and scale (its key). Glass over
a tiled layer cuts its cells over the same grown extent (cells anchored
at the layer's corner, negative indices before it; the grid the glass
inputs are windows of grown to match). A derivative larger than one
texture where the source fits is read in cells too
(`node::draw_frosted_oversized`, through the layer's `LAYERS` noting),
never cut back to the source; a texture no layer drew is read in cells of
the texture itself (`texture_source`: a node standing for it, its own
texture the source, placed where the store last saw it composited; kept
while read, let go of after `GLASS_KEEP` frames unread;
`an_oversized_texture_is_read_in_cells`: 0 bytes from the fitting
derivative). Evidence (`tests/glass_reach.rs`, CPU and wgpu): glass
against the grid path for a blur and a chain with a drop shadow, at whole
and fractional positions, plain and with each comparable path-switching
feature (corners, opacity, a member): byte for byte at whole positions
(D57: corners outside their squares; the group's surface is the
filtered backdrop stored once, and the opacity applies once, in the
composite reading it; both paths anchor a blur's reductions at the device
lattice's origin, `FilterJob::with_anchor`, where glass anchored them at
its source's corner and the grid at its input's, 1 step apart for a
halved blur); the same picture in cells and in one texture, and for an
oversized derivative read in cells.
`tests/frosted_compat.rs`: the 12 px corner case agrees outside the
corners' squares (within that one step, 4 px of the spill), and each
`frosted` scene is within 0.94 steps of the true Gaussian over the whole
pane, past the source too (the baseline was up to 86 steps off there: it
drew nothing past the source).

### Source-owned snapshots (D19)

A `Backdrop::of` read is a **snapshot read** when the source lies outside
the pane's scene (another outermost layer of the window, a texture no
layer draws: D11) or when the source holds the pane, directly or through a
chain of named reads (feedback, D8). Every snapshot read of a source on
one renderer samples the **source's own snapshot** (`node::Snapshot`),
never a capture of its own: one per source and renderer
(`TextureRenderer::frames_of`), shared by all its readers. Same-scene
reads that are not feedback stay live, drawn with the scene.

- **What it holds.** The source as a completed frame left it, immutable
  until the next boundary, in the source's own coordinates: a layer's own
  plane without its own effects and its members, over its extent grown by
  their overflow (`overflowing`), at its texture scale, with the pictures
  its textures were recorded for (`as_last_drawn`); a 3D context's root as
  glass reads one, its planes as last drawn, in the space they were
  projected into; a texture no layer draws, its texels copied. Too large
  for one texture, it is taken in parts (squares up to 4 096 texels with a
  2-texel gutter, drawn through `Composite::owned`, so they meet without a
  seam). Its placement is the window's logical pixels where that frame
  drew the source, so a scale change since leaves it where it lay.
- **How it is read.** Each reader samples it through its own current
  transform (`pane_back`): a reader that moves samples elsewhere in the
  same snapshot, never what an earlier position of its own happened to
  cover (the rejected pane-grid snapshot did). A plain `Surrounding` read
  under a rectangle reads it as glass does — the snapshot texture is
  placed in the store (`place_for_glass`) and its derivative is cached by
  the snapshot's record, shared by every glass reader of it; a snapshot in
  parts, and every other named read, draws it in the pane's grid.
- **First read.** A snapshot is taken at a boundary for a source some
  reader asked for (`demand_snapshot`) in the frame before or in this
  frame's update (a layer asks in `update`, before the boundary). So a
  reader added to an interface whose source was drawn in an earlier frame
  reads it from its first frame. A source with no completed frame (the
  window's first frame, a source just added) has no snapshot yet: its
  readers read a transparent backdrop (their content still draws) and ask
  for the next frame. A closed source (its layer gone) reads nothing, not
  the texture it left, from the boundary after the frame that removed it
  (D31, below).
- **Frame consistency.** Every read on one renderer between two
  boundaries sees the same snapshot: the source as the latest frame
  completed before the boundary left it, whatever order the frame draws
  scenes, readers and the source in. All snapshots of a boundary are taken
  into the textures not being read (a reader inside a captured source sees
  the previous snapshots) and published together, so a cycle reads one
  boundary throughout. Snapshots are kept per renderer and taken only from
  what that renderer drew. Across windows the same snapshot is D15's
  transported unit, at the latest fully completed version; where it lies
  under a reader is D21's explicit mapping. A publishing window wraps its
  root in `publishing(publisher, ..)` and a reader supplies that publisher
  and mapping with `with_publisher`/`with_mapping`. Renderers made by one
  luminate compositor share its publication domain; independently made
  compositors use a `PublicationScope` and include its `wakes` subscription
  or `wake_task` in their application wiring.
- **Feedback on the same snapshot.** D8's history is the source snapshot
  too: the recurrence's complete state is the source as it was drawn
  (D12's comparison of it is exact and complete), the same draw-order
  independence holds, every reader of the source (feedback or not) shares
  one version, and a moved or resized feedback pane reads the source where
  it lies now rather than transparency past its old coverage. The cost: a
  boundary takes the source's whole extent, not only the pane's rectangle.
- **Evidence** (`tests/cross_scene.rs`, CPU, AMD and llvmpipe): reversed
  scene orders byte for byte; a hidden reader shown again reads the latest
  snapshot; a closed source reads nothing from the frame after its removal
  (D31); a cross-scene cycle draws alike
  in three orders and settles; a moving reader shows the source's colour
  everywhere it lies (red with the snapshot cut to half its source); three
  readers keep one snapshot and record what one reader records (red with a
  snapshot per reader). Fail-first probes, red on all three adapters:
  without the update-time demand (`a_reader_removed_and_added_again`),
  with "asked" judged per reader (the cycle never stops), with device-pixel
  placement (`feedback_through_scale_changes`), without the context lookup
  (`three_d_draws_as_flat`, 215 steps).

### Ownership, store identity and copy-on-write tiles (D22, D23)

- **Ownership (D22).** A store's snapshots and its boundary state are in
  its `SnapshotStore` (`node::Registry`), owned by the texture store and
  shared by the renderers sharing it. The store id is drawn from a
  process-wide count and never reused. A reader keeps a `Weak` to the
  registry: it names nothing once the renderer is gone. Test:
  `cross_scene` `a_dropped_renderer_frees_its_snapshots` (the store's
  registry is freed with it; the next store, at the same address in the
  CPU run, starts empty and reads as a first window). Red with a
  thread-wide registry, as before D22.
- **Store identity guard (D21 review Q10).** `LAYERS` is keyed by (store,
  texture); `TiledSource` and `ContextSource` carry their store. A boundary
  takes, and glass reads, only what its own renderer drew. A source only
  another renderer drew reads transparent, reported once per reading
  store and source (`testing::foreign_source_reads`). Test T0:
  `cross_scene` `a_source_of_another_window_reads_nothing`. Before the
  guard, window B's boundary took A's source into B's store (2 textures
  recorded, 1 held); the picture stayed transparent only because A's
  textures are not in B's store. Nothing resolves a source by another
  renderer's entry or by the registry's order: a layer records the store
  that drew or updated it (`Node::drawn_by`), and its stamp and its
  feedback-cycle lookup use that store's entry only (D21 v2 review, Q7).
  Test T0b: `a_cache_drawn_by_two_windows_reads_each_windows_own`, one
  cache drawn red by A and blue by B, both draw orders, both insertion
  orders, 8 fresh caches each. Green on CPU, AMD and llvmpipe. Never seen
  red: with the iteration-order lookup restored it stays green, as that
  lookup fed only a stamp and the cycle classification.
- **Every glass registry by store (D27).** `TILED`, `FLAT`, `CONTEXTS`,
  `LAYERS` and `TEXTURE_SOURCES` are all keyed by (store, texture)
  (`node::Noted`): one cache drawn by several windows' renderers is noted
  once per renderer, where that renderer drew it, and forgetting it
  (`forget_for_glass`, `forget_context`) forgets only that renderer's
  noting. A source only another renderer noted still reads transparent,
  reported. The registries keep no reader's placement: each read carries
  its own (D21 v2 §5). A dropped store's id goes into `DROPPED_STORES`,
  and the next boundary on the thread lets go of its notings
  (`forget_dropped_stores`), even while its layers live on (an interface
  outliving its renderer). Test: `cross_scene`
  `concurrent_publishers_read_each_their_own` — three windows (two at
  once, then one dropped and a third joining) drawing one cache in their
  own colours, each frame equal byte for byte to that window's scene drawn
  alone, both draw orders; a 3D context read by `Backdrop::of` and a
  flattened picture read by frosted glass (painted after and before the
  source). Red on CPU, AMD and llvmpipe with the last drawer's noting
  replacing the others (as before; the context case, 4 800 values a frame),
  and with the dropped store's notings kept (3 left). The flattened
  picture's case was never seen red: a live read follows its own window's
  noting within the frame.
- **Members as last drawn (D26).** iced matches widget state by position,
  so a child removed from a source's `Stack`, or two children swapped,
  drops the state of every later child in the frame's build — before its
  boundary — and each dropped state took its node out of the parent's
  members. The parent now keeps its members as last drawn
  (`Node::members_drawn`, set by `Node::remove_member` before the first
  such removal, cleared when its content is drawn again), and
  `as_last_drawn` draws them, with their pictures as they were. Test:
  `snapshot_tiles` `every_boundary_takes_the_source_as_the_frame_before_left_it`
  — a member removed (the second, the first), two swapped, one moved by
  its layout, one's clip shrunk, one given a filter; on the change frame,
  the frame after and settled frames, the published snapshot's members
  (`testing::snapshot_members`) are the frame before's, and the readers
  equal a fresh window's that drew the frame before (after the one before
  it, which decides rest or motion) and reads it. One texture and tiles,
  both edges, scales 1 and 1.25. Before: 1 of 7 members (removing the
  second), none (the first), 5 (the swap), and the reads up to 240 off.
  Attachments, clips and order are set only by a draw of the parent's
  content (`Parent::join`), which the boundary precedes, and filters are
  in pictures: nothing else to restore. On wgpu this needed D30's
  settling (below).
- **Closure at N + 1, continuity by source (D31).** Absence is part of the
  completed frame, published at the same boundary as any other change.
  Frame N − 1 contains the source. Frame N's build drops its widget state,
  and frame N still reads N − 1's completed snapshot. Frame N + 1 reads it
  closed.
  - **How.** `State`'s drop calls `node::left_tree`. If a live renderer of
    the thread holds a snapshot of the source and noted this node as it
    (`LAYERS` or `CONTEXTS`), the node is kept in `CLOSING` under that
    store until the store's next boundary (`publish_feedback` ends with
    `release_closing`). Only the node is kept: its textures, pictures and
    the members as last drawn, which `as_last_drawn` needs, and no widget
    state. A dropped store's are let go of with its notings. A reader asks
    for the frame after (`feedback_redraw`: `is_closing`), so an idle window
    publishes the absence too.
  - **Glass.** Glass reading the source live reads it as gone, as before.
    Its `TILED` and `FLAT` notings are dropped, and the oversized and
    context reads skip a closing source.
  - **Continuity.** A source made anew under the same renderer with the
    same cache keeps reading on. That covers a column around it, another
    `Stack` slot (iced matches state by position) and a whole new
    interface. The new node is noted in frame N's draw, after the boundary,
    so no boundary finds it closed. Continuity goes by source identity
    (store, texture), not widget-state lifetime. A new renderer is another
    store, a registration of its own: the page on its first frame, never
    another store's node. (iced's `container` passes its content's tree
    through, so wrapping in one keeps the state anyway.)
  - **Tests** (`cross_scene`, CPU, AMD, llvmpipe):
    - `a_closed_source_reads_nothing` (expectation changed: the removal
      frame reads the source);
    - `a_source_made_anew_reads_on`;
    - `a_source_removed_then_drawn_again_reads_each_frame_before`: a layer
      and a 3D context's root, two readers in other scenes before and after
      the source, every frame;
    - `a_new_interface_reads_on_and_a_new_renderer_starts_anew`.

    Each also checks that nothing stays kept past a boundary
    (`testing::closing_sources`). All four were red with the keeping
    switched off, on all three adapters. The new renderer's half was never
    seen red.
- **Recording at rest on wgpu (D30).** iced_animate's `Shape` snaps its
  quad to the device grid only when its box is where its last draw put it.
  So its first draw, and a draw after a move, are soft-edged, and a
  texture keeps the draw it was recorded from. A retained window's pixels
  then depended on its history, and differed from a fresh window's by up to
  105 steps at 1.25. Two passes make recording history-free (wgpu only;
  tiny-skia draws a quad alike either way):
  - `Layer::first_draw`: before a layer's first pass over new widget
    states, one pass with primitives dropped, under the same culling.
  - `Layer::settle`: a pass that drew or kept quads unsnapped where
    snapping is on (`renderer::UNSNAPPED`) leaves the layer unsettled. It
    records again at the first frame its content holds still, once per
    layout.

  Tests: `snapshot_tiles` `gpu::a_window_with_history_equals_a_fresh_one`
  and `gpu::every_boundary_…`. Attribution and cost (D33):
  - soft quads count for the layer whose texture or list holds them: a
    member's own pass (`Role::Member`) and an outermost layer's records
    restore `UNSNAPPED` after them, so a parent is never charged with a
    member's quads (`layers` `gpu::a_live_member_updates_without_its_parent`);
  - a warm-up joins members and does no work of theirs (`WARMING`); and a
    display list is not warmed up at all: a first capture of new content
    is captured again only if it drew soft-edged quads
    (`Layer::capture_plane`), so content with no history-dependent
    drawing is traversed once, as on tiny-skia (`culling`
    `gpu::an_eligible_path_draws_nothing_out_of_view`: 3 text runs, was 9).
- **Settling frames (D32).** A frame that draws something soft-edged as
  moving asks for the frame after, which draws it at rest
  (`iced_animate::settle`):
  - `Shape` asks from `update` when its box is not where its last draw put
    it (`Reason::Moved`, or `Reason::New` with no last draw) and it would
    snap at rest; its snap rule is unchanged;
  - a layer passes on what its content asked for (`settle::capture`): a
    layer inside's ask always; on wgpu a moved `Shape`'s when the layer
    records this frame and its content is not new (new content is warmed
    up); and asks itself when it is composited in motion (`at_rest`, both
    backends: its origin is unsnapped and its texture supersampled for
    motion, the "Cached origin" case of the same gap), or, on wgpu, when it
    records content whose last pass drew soft-edged quads (`soft`). The
    settling frame records it again (`settle`'s invalidation in `update`);
  - **The root (D35).** The asks go to the window's root, the only widget
    that asks the window for settling frames: `settle::root`, which
    `iced_luminate::application` and `iced_luminate::daemon` (iced's own
    builders, with the view wrapped and `update` counted) put around every
    window's view, keyed by its `window::Id` for a daemon; an
    `iced_animate` `Host` at the top of a view is a root too; a root inside
    a root passes through. Inside no root an ask goes nowhere (no settling
    frame; D38: warned once, `settle::unserved_asks`). The contract is one
    outermost root over the complete view (D40, D41); roots keyed by one
    window's id side by side are diagnosed (`settle::duplicate_roots`),
    neither taken for the window's. Widgets inside reach the root through
    the call stack of its `update` (`settle::capture`), never by address.
  - **What the root sees.** iced 0.14 updates the root last for each
    event, in a fresh shell, and overlays before it in shells of their own
    through the root's `overlay()`, which the root relays (an overlay that
    captures an event serves it, since iced then skips the root). As the
    only writer of settling requests, the root knows every request it
    reads is genuine (the D34 `before` heuristic is gone).
  - **Accounting (Q3, conservative).** Work: any event the interface
    receives other than `RedrawRequested`; a view built anew between
    frames (`diff`: messages rebuild every window's view, a resize and a
    relayout task too); a message the application processed between frames
    (`settle::message`, from the entry points' `update`); the last update
    pass's `NextFrame`, or an `At` the frame reached (Q4: iced keeps the
    last pass's request only). What a frame does inside itself (more
    passes, a layout its `RedrawRequested` invalidated, a message it
    produced, processed before it is drawn) is no work for its window. A
    frame is settle-only when the root observed no work since the frame
    before was drawn; the first frame of a window, or one after a frame
    never drawn, is ordinary. Redraws the root cannot observe (`RedrawAll`,
    a failed present, a system theme change, widgets outside the root):
    `docs/known-issues.md`, with the iced lines.
  - Coalescing: the root asks at most once per update; every ask of the
    frame is served by the next frame. Termination: no ask is honoured in
    a settle-only frame, and settling produces no work (the root never
    reads its own request back, a frame's own doings are no work), so a
    settle-only frame always follows an ordinary frame of its window: at
    most one settling frame per ordinary frame, for any layout cycle.
  - **Window identity.** The record is the root's widget state. iced keeps
    one interface per window keyed by its `window::Id` (never reused) and
    drops it with the window, so the record is born and dropped with it
    and never moves; no renderer address or frame instant identifies
    anything (D34's address hint, `WINDOWS`, `Record`, `Relay`, the frame
    records' merging and the layout rules are removed). A root given its
    window's id starts afresh if its interface ever belonged to another.
  - **Participation contract** (rustdoc of `iced_animate::settle`): a
    widget whose pixels at rest depend on what it drew before calls
    `settle::ask(reason)` from `update`, on the `RedrawRequested` whose draw
    is by history, in every pass of the frame; a widget passing on only
    some of its content's asks wraps the content's `update` in
    `settle::capture`. No state, no hooks, overlays included. Audit (D34):
    `Shape` and the layer are the workspace's only history-dependent
    drawing a settling frame completes; both participate.

  Tests: `luminate/tests/settling_entry.rs` (CPU and `gpu::`), through
  `iced_luminate::daemon` and `application` driven by a headless copy of
  `iced_winit`'s run loop, no host and no root of the test's own: a widget
  after every layer and an overlay outside every layer stepping the layout
  with their own frames; a task message before the settling frame,
  `RedrawAll` on it and at rest, a failed present, a timed request firing
  after it; two windows (cycling layouts 2/3, 3/2, 2/2; a message from one
  window's frame moving the other); identical frame instants across
  windows, a window closed and another opened with its renderer at the
  same address, a renderer moved, an always-asking widget. The real loop:
  `luminate/examples/settling_probe.rs` (two windows of a daemon under
  Xvfb, self-checking). `tests/settling.rs` (CPU and `gpu::`): a view
  change, a discrete resize, content inserted inside a layer (no frame)
  and above it, under a host and under `settle::root`, a bare window (no
  frame), an uncached shape, widget states made anew during motion,
  layouts cycling with periods 2 and 3, an overlay's animation, a timed
  request due on the settling frame, an event-invalidated layout.
  `iced_animate` `settle` unit tests: the accounting rules, a root inside
  a root, overlays, another window's id. Limits: `docs/known-issues.md`.
- **Copy-on-write tiles (D23).** Past one texture a layer's snapshot is in
  tiles of `SNAPSHOT_TILE` (512) texels, with a 2-texel gutter, on a grid
  anchored at the extent's corner, sampled through `Composite::owned` as
  parts are. Each version records what it was taken from (`Elements`):
  - the source's picture (changed: all damaged);
  - its own plane, by its texture's records and tiles; a pending
    invalidation or a live plane counts as changed;
  - each member's footprint (`footprint`: reach and filter extents) and a
    stamp of its subtree. A subtree drawn live, or holding a backdrop,
    gets a stamp that never repeats.

  `damage_between` gives the old and new footprints of what changed,
  joined or left; a new member order, or a moved grid origin or scale,
  damages everything. A tile of the same rectangle that the damage (plus
  2 texels) does not reach is shared with the published version. Others
  are recorded into spares, that is, textures of replaced versions that
  nothing else holds (`TextureCache::is_sole_handle`), else new ones.
  Unused spares are let go of at each boundary.
- **Measurement** (`snapshot_tiles` `measure_snapshot_tiles`, 2 048²
  source, 64 members, tiny-skia, per boundary). One texture took about
  100 ms whatever changed; a full copy in tiles about 600 ms at every
  side. Copy-on-write, by side 256 / 512 / 1 024:
  - 1 member changing: 67 / 91 / 192 ms;
  - 16 changing: 200 / 194 / 328 ms;
  - all 64: about 600 ms.

  AMD (RADV), CPU encoding time per boundary: one texture 5–7 ms; a full
  copy in tiles of 256 / 512 / 1 024 about 70–86 / 25–31 / 13–16 ms.
  Copy-on-write, by the same sides:
  - 1 member changing: 10 / 5 / 5 ms;
  - 16 changing: 23 / 9 / 6 ms;
  - all 64: 56 / 19 / 9 ms.

  So a source that fits stays one texture (also read as glass), and tiles
  are used only past one texture, at 512: the steadiest on tiny-skia, and
  within a few ms of 1 024 on AMD.
- **Equivalence** (`snapshot_tiles` `copy_on_write_equals_a_full_copy`,
  CPU, AMD, llvmpipe). A moving member, a removal, right and bottom
  overflow growing and shrinking, left overflow, a blurred member whose
  blur crosses a tile edge, colour changes, and a held version. At scales
  1 and 1.25, both edges: copy-on-write equals the full copy in the same
  tiles on every frame, byte for byte. At scale 1, tiles also equal tiles
  of another side and one texture. At 1.25 they did not (D25): each part
  was recorded under its own `f32` translation, so the resampler found
  every member's texel position through a map evaluated in that part's
  own pixels (traced in takeover 22: the first differing operation is
  that coordinate conversion; the member textures and the blending were
  the same). Now (D28) every part is recorded in the snapshot's one
  device grid (`TextureRenderer::record_in_grid`): the same translation
  for all, the part's place in the grid by whole texels, every device
  position — raster bounds, sample points, clips, edges, on wgpu the
  fragment's pixel — computed in that grid, and only the finished raster
  moved by whole pixels. Every partition then holds the texels of one
  texture (`every_partition_holds_the_texels_of_one_texture`, CPU, AMD,
  llvmpipe). Not covered: what `iced` itself rasterises into a part.
- **A pane's backdrop is cut to its box (D28).** In the pane's grid the
  backdrop texture covers the box in whole texels; it is now cut to the
  box exactly, as glass cuts its pane (`Composite::to_content`), instead
  of showing over the whole texel a box edge ends in (glass and the grid
  were 113 steps apart there at 1.25).
- **One lattice per logical target (D44 R1', P1 and P2; takeover 25).**
  A recording that is a window of a larger logical target (a group's
  surface and its tiles, glass cells, filtered chunks, a pane's grid
  backdrop) is recorded through `record_in_grid` at its whole-texel
  offset in the target's grid, under the target's own translation
  (`node::record_window`, `record_at`): every window computes every
  position as the whole target would, and the partition only chooses
  which texels it holds. A window off the target's grid, or past `2^22`
  texels from its origin, is recorded from its own corner as before
  (`grid_offset`). A reader inside such a recording is placed by this
  frame's owner composite (`PLACEMENTS`, `to_window`), pushed when the
  owner records it; a recording with no owner placement falls back to
  where its texture was last composited (`resolve`). Recordings holding a
  `Backdrop::of` reader are kept by that placement (`placed_stamp`).
  A pane over a named source drawn into a recording its owner placed this
  frame reads in its grid, never as glass (Q-R1). A group's surface is
  read texel by texel on wgpu, in one texture and in tiles alike (D48).
  Evidence: `tests/partition_lattice.rs` (T1-a, T1-b, T1-c, T1-e, a
  turned group, whole/tiled transitions). Not built: `record_in_grid`'s
  rebasing past `2^23` texels (Q-R8, deferred: D53, `known-issues.md`)
  and live display lists (D42 point 3).
- **The read object (D44 R2; takeovers 28–29).** Every composite read
  texel by texel (group surfaces, tiles, snapshot reads, glass cut from a
  tiled layer) and every software composite finds the texel a device
  pixel reads through one `read::ReadMap`, built in `f64`: the lattice
  anchor `L` and the source anchor `U` are integers at the **layer's
  origin corner** (`U` at the read's centre only behind the eye; D55.4,
  accepted — centre anchors read a huge canvas and a small one 1 step
  apart, `tests/tiles.rs`), the rebased map rounded to `f32` once, and the
  pixel measured from `L` as an integer, so the evaluation does not depend
  on a pixel's distance from the target's origin or on the partition. The
  evaluation is in a fixed order with every product and sum guarded and
  the exact `divide` (`composite.wgsl` `read_point`; `ReadMap::eval` and
  `resample.rs` on the CPU, where Rust never contracts); an affine map
  skips the division. `tests/shader_algebra.rs` holds the pattern (T2-c,
  "read row", "read U + u/w"): guarded, bit for bit the CPU's on AMD and
  llvmpipe; plain, the row is kept on both and RADV's `/` lands off.
  Removing the guards from `read_point` was never seen red on AMD or
  llvmpipe (takeover 29: `partition_lattice`, `snapshot_tiles`,
  `snap_reads`, `seams`, `glass_tiles`, `tiles`, and `glass_reach` on AMD;
  llvmpipe's `glass_reach` was red in that run for another cause, D56).
  A whole-texel copy is decided exactly (D52.3).
  Glass over a whole derivative reads through the read object as well
  since D65 (takeover 36: no read goes through the hardware's filtering);
  `glass_reach` green on Intel and llvmpipe with it. D56's canonical glass
  order and a strict `glass_reach` are separate work.
- **`Snap` reads the nearest texel (D45, D54, D55).** An explicit `Snap`
  (a layer's `filter_quality`, `set_filter_quality`, or a `Composite`
  built with it, D55.2) keeps snapping the geometry where it can (D55.1)
  and reads, for every device pixel, the texel whose square `[k, k + 1)`
  holds the pixel's centre mapped into the texture (no rounding of the
  map; a point on a boundary belongs to the texel after it, negative
  coordinates alike: `floor`), never a blend; nothing is drawn where the
  point falls outside the layer's grid (for a cut composite, outside the
  texture as recorded). One rule on every path: ordinary layers, their
  tiles, group surfaces, snapshot reads, and 3D context planes
  (`composite.wgsl` and `context.wgsl` `reconstruct_at`, `resample.rs`
  `Kernel::Nearest`), on both backends; wgpu reads it texel by texel,
  never through the hardware's filtering. In a 3D context, geometric
  coverage applies to the projected plane and its clips. A painted edge
  inside a recording's transparent padding is a texel boundary: a
  full-coverage pixel there shows the texel selected by its centre.
  An automatic tier is resolved
  before a composite is built (`TextureRenderer::read_quality`): the
  automatic `Snap` (a software adapter's) snaps the same geometry but
  reads bilinearly; explicit `Bilinear` is bilinear everywhere. The
  resolved quality is what composites, snapshot reads and their stamps
  (`Behind::stamp`) and the software resample key (`ResampleKey`) carry.
  Minification stays separately specified: nearest decides no
  prefiltering. Evidence: `tests/snap_reads.rs` (turned, scaled, under
  perspective, translated; tiles against one texture; a group; context
  planes; CPU/GPU picks; the automatic tier), `snapshot_tiles`
  (`Snap` readers), `backend.rs` (`Composite::new(Snap)`).
- **The sampling contract of a snapshot read (D43).** Two operations,
  defined apart:
  - *Sampling the source snapshot into the filter's input* honours the
    reader's own `filter_quality`, as its composite resolved it (its
    setting, else the renderer's tier as it reads): `Bilinear` (and the
    automatic `Snap`), `CatmullRom`, or an explicit `Snap`'s nearest
    texel (D54). It is always the
    explicit sampler, texel by texel in the snapshot's one grid, weights
    in `f32` (`reconstruct_at` and its `tap` in `composite.wgsl`;
    `resample.rs` on the CPU), for a snapshot in parts and in one texture
    alike (`draw_snapshot`, `Composite::owned`): never the hardware's
    filtering, whose 8-bit weights rounded a one-texture read 1 step from
    its parts. The explicit bilinear is the canonical bilinear mode.
  - *Sampling intermediate and final filtered surfaces* is the filter's
    own: inside the chain the reductions and their expansions
    (`effect.wgsl`, `iced_animate::filter`); the grid's final read of
    its filtered backdrop is a copy at a whole-texel offset, which every
    kernel reads alike (verified: Catmull-Rom there changes no pixel);
    glass reads its derivative bilinearly, so as not to sharpen what it
    blurred.

  Verified (takeover 24, `c24/p1`): takeover 23's 26-step discrepancy on
  AMD came from the first operation. Restoring the adapter's tier in
  `draw_snapshot` alone reproduces it pixel for pixel (device (39, 28),
  grid [0, 11, 43] against glass [15, 25, 55]); forcing Catmull-Rom on the
  grid's final read changes nothing. Equality per quality within each
  backend: `snapshot_tiles` `copy_on_write_equals_a_full_copy` for
  bilinear and Catmull-Rom readers, which also asserts that a
  Catmull-Rom reader's grid read differs from a bilinear one's at 1.25
  and equals it where the snapshot lies on the device's texels (red on
  CPU, AMD and llvmpipe with every read forced bilinear). Glass does not
  sample the source before filtering; D44's canonical order adds that
  step, with the reader's kernel. Cost (`measure_snapshot_read_kernels`,
  six full-window readers at 1.25, dev profile, wall clock per frame):
  explicit against hardware filtering of a one-texture snapshot is within
  run-to-run noise on AMD (bilinear 14.5 and 14.7 ms against 11.2 and
  14.0; Catmull-Rom 11.9 and 13.5 against 12.7 and 12.9) and on llvmpipe
  (bilinear 38.7 against 39.8, Catmull-Rom 51.3 against 51.0); the
  read alone is not isolated by this measurement. Catmull-Rom over
  bilinear: +12.5 ms on llvmpipe (about 2 ms a read of 600 × 475), none
  measurable on AMD or tiny-skia (437 ms either way).
- **Native snapshot minification (D44 R2-F).** A minifying snapshot read
  integrates the projected device-pixel footprint over an immutable,
  version-owned mip chain of the snapshot's native stored bytes. Its mip
  tiles are demand-built and COW-reused only under the exact logical-grid
  and storage-layout key. A source clip never enters the shared mip bytes:
  a coarse cell crossing it descends to level zero instead. The area sum's
  operation order is canonical `(effective level, source y, source x)`,
  including those clip-descended cells. CPU and GPU use that same order;
  physical cache windows only divide it into resumable row segments and
  may not form per-window subtotals. Each GPU row segment dispatches only
  the conservative destination rectangle whose footprints meet the row.
  `snapshot_area_gpu_tests::native_snapshot_area_streams_windows_in_canonical_row_order`
  is byte-sensitive: the canonical answer is 155, while summing a complete
  left window before the right one is 156. The 64-square work-count unit
  records 16,384 affected destination invocations instead of 1,048,576
  full-output-per-row invocations. ReadMap evaluation, level choice,
  polygon clipping, accumulation, division and the final level blend keep
  the CPU's explicit f32 operation sequence with guarded operations and the
  shared exact shader division.
- **Fail-first**, red on CPU, AMD and llvmpipe:
  - no damage, and no old footprint on a move: the equivalence test;
  - recording into held spares: `a_held_version_keeps_its_texels`;
  - unit tests on `damage_between` (`node/snapshot_damage_tests.rs`, CPU)
    for no damage, no old footprint, and no removal.

  Never seen red in the rendered test: dropping removals (a removal from
  a `Stack` re-records the source's own plane, which damages it all), and
  footprints without filter reach.

### Feedback (D8) and when it stops (D12)

A pane whose named source holds it reads the source's snapshot (above):
the previous frame. The window's first frame reads a transparent backdrop.
Each window's boundary takes only what its own renderer drew
(`TextureRenderer::frames_of`): found in takeover 7, one window's
boundary had published and compared another's panes
(`feedback_windows_are_independent`, red before: 600 px).

Feedback asks for the next frame until a fixed point is established, and
only then stops. A boundary compares its capture with the one published
before it exactly (`TextureRenderer::compare_textures`): on the CPU byte
for byte over the premultiplied pixmaps with their sizes and scales; on
wgpu a compute pass that compares every texel's stored values bit for
bit and reduces to one "changed" flag (`shader/change.wgsl`), read back
asynchronously, never waited for, its answer tagged with the boundary
frame it is about (a snapshot in parts: decided once every part is back).
No hash. The snapshot is the recurrence's whole state: the next frame reads
exactly it (alpha, size, scale, format, parts and placement, all
compared). The stop needs, at once: the newest decided comparison says
"unchanged"; the source's inputs (`snapshot_inputs`: every layer's
version, texture records, tiles, picture, other backdrops, and where it
was drawn) stayed the same from the frame before that snapshot's
predecessor until now; and nothing of the source is waiting to be
recorded (an invalidated texture). An "unchanged" about an older
snapshot says nothing of inputs after it; an answer still on the GPU keeps
it running. Nothing promises that feedback settles: one that oscillates
or keeps changing runs on (`oscillating_feedback_runs_on`). A frame no
snapshot read of the renderer asked for may change the source: one more
is asked. "Asked" is judged for the frame, not per reader: judged per
reader, two feedback reads each took the frame the other asked for as
unasked and asked in turn for ever (the cross-scene cycle that never
settled in takeover 13; the snapshots had reached their fixed point).

The redraw is asked of the window by the outermost layer, not of the
layers around the pane: a layer reads a redraw its content asks for as a
reaction and records itself again, which for the source holding the pane
re-recorded it every frame and kept every input changing (the takeover-6
`feedback_settles` defect: the source's records and version drifted each
frame).

Feedback is a deliberate one-frame delay: each frame's pane is a
function of the previous frame's picture. `tests/feedback_lifetime.rs`
checks every frame against a one-step reference composed in `f64` from
the previous frame's own pixels (each 8-bit store rounding either way),
with the source in tiles (a pane across a tile seam; the snapshot in
parts), the pane resized (the added part reads the source's snapshot
there), the window resized; a reader removed (the window draws as a fresh
one, and stops asking) and added again (its first frame reads the
snapshot, then frame for frame a fresh window that drew the source
without it first); a source of a cycle removed (it
settles); the scale changed (1 → 2 → 1.5, and a source in tiles 1 → 2)
and the source resized. Each settles on the never-stopping reference's
picture, on the CPU, AMD and llvmpipe.

The boundary takes the source as the frame before left it. Each
layer's `update` writes the frame's picture before the boundary, so the
snapshot (and the stamp it is kept by) draws every layer of the source
with the picture and version it had before the frame's first write
(`as_last_drawn`): the picture its textures were recorded for. Drawing
the new picture over the old textures read, after a scale change, a
texture recorded at one scale as one at the other (at 1 → 2 the reduced
level held a quarter of the source).

Residual: a change first drawn in the frame the feedback stops in, by a
cause that asks no further frame and leaves no texture invalidated before
that frame's update, is picked up by the next frame drawn for any reason.

### In a 3D rendering context (Q9)

In a context, paint order is the context's exact depth order
(`scene::order`), and a plane the order cuts in pieces has a backdrop per
piece: what is painted before that piece. `context_with_backdrops` orders
the planes once and draws the context piece by piece in that order
(`ContextPlane::piece`); for each piece of a plane with a backdrop filter,
its backdrop is the layers painted before the context (when the backdrop
root is outside it) and the context's pieces ordered before it, its own
and its descendants' left out, carried into the plane's grid through the
inverse of its projection, filtered, and drawn under the plane's texture —
so the plane's corners and opacity apply to both. Pieces with the same
prefix share one backdrop. In the legacy runs-off
`context_with_backdrops` path, a plane in tiles is not given one (logged).
With composition runs enabled, context glass is expanded into its
logical Reader/P/G roles and multipart named reads before the legacy
piece-baking path, so storage partitioning does not remove its backdrop.

The pieces are resolved in order, each reading the earlier pieces as drawn,
their own backdrops in them (review r1 finding 6), except its backdrop
root's own plane, which shows without its effects, as `render_prefix`
draws it in 2D. A filtered plane's filter applies to its backdrop and its
picture as one group (`compose_plane`, the picture before its filter kept
in `Node::plane_group`; finding 7). A plane reading a named source
(finding 8, D5) gets one backdrop for all its pieces, made in its grid as
a layer drawn flat makes it (`prepare_backdrop` with `grid`), composited
under its texture.

**A backdrop filter flattens (D16).** A `preserve-3d` layer whose backdrop
filter is anything but `none` — an identity such as `invert(0)` or
`blur(0)` included — has a used `transform-style` of `flat`
(`Layer::preserves`; the authored style is kept, so `none` makes it 3D
again, an animation included). It is not made a group by it. This is an
interoperability decision under an unresolved spec: CSS Transforms 2
§7.1's grouping list leaves `backdrop-filter` out (fxtf-drafts#357).
- Chromium draws such a layer flat; that is verified by its pixels.
- WebKit and Gecko point the same way only in their source. Firefox
  headless applies no backdrop filter, so its pixels say nothing here.

Its members are drawn into its plane in paint order; the layer still
takes part, as one plane, in a context its parent establishes. So a
context root never has a backdrop filter. The finding 9 case, a
`preserve-3d` root with its own backdrop, is now that layer drawn flat,
backdrop included.

Evidence: `tests/backdrop_flattens.rs`, on tiny-skia, AMD (RADV) and
llvmpipe:
- a root and a nested layer, for `invert(1)`, `invert(0)`, `blur(0)` and
  `blur(4)`, each equal byte for byte to the layer authored flat;
- `none` as the control, still 3D;
- the colours worked out independently, the root's inverted backdrop
  among them (finding 9);
- an animated `none` → `invert(1)` → `none`, every frame equal to a
  fresh renderer and flat exactly while the value is not `none`.

Fail-first, with probes since removed: without D16 the flattening checks
fail. Without D16 and with the root's own backdrop dropped, the finding 9
check fails too.

**A filter flattens, identities included (D18).** Likewise a
`preserve-3d` layer whose `filter` is anything but `none`: CSS Transforms
2 §7.1 lists `filter` "other than none", and Chromium and Firefox draw
`filter: invert(0)` flat. A list of identities still filters nothing and
does not group (`grouped` is unchanged); only the used style changes,
derived in the same place (`Layer::preserves`), so a switch to or from
`none` rebuilds the scene, an animation included. Before D18 only a list
that changes something flattened (through grouping). Evidence: the same
`tests/backdrop_flattens.rs` scenes, each run with the list as the
layer's `filter` too (the squares filtered, the backdrop the background):
root and nested, the four lists equal to the layer authored flat, `none`
the control, the transition flat exactly while the value is not `none`.
Green on tiny-skia, AMD and llvmpipe; fail-first with a probe (since
removed) that kept identities 3D: red on all three, at `invert(0)` and
`blur(0)` (root and nested, 180 steps) and at the transition's two
`invert(0)` frames.

Glass
over a context reads its pieces as drawn, backdrops included. Evidence:
`tests/backdrop_equivalence.rs`, each backdrop and filter feature drawn
flat and as a flat-equivalent `preserve-3d` context, alike on both
backends (exact, or within a control's own context divergence: rounding,
edges), every frame equal to the first, no glass re-blur at rest; and the
review's colours for findings 5–9; `tests/differential.rs`
`three_d_backdrops_follow_their_scene` (retained = fresh). A plane's
backdrop texture is kept while its composed texture is reused (it is
evictable otherwise and would be filtered again at rest).

## Glass on the shared kernel

`frosted(source)` filters the source's flattened picture whole, at its own
resolution, with `[blur(radius)] + filter`, and reads it past the pane
(`Surrounding`). Glass over a tiled layer is cut into cells, each filtered
on its own: a cell's input starts on a multiple of the chain's coarsest
reduction block (`FrostPlan::block`), so its reductions fall on the
layer's and every level gives the same picture (`tests/glass_cache.rs`).
`Frosted::downscale` and `Frost::downscale`, which no longer changed
anything, are removed (D7); so is the deprecated `Composite::filter`
builder (D3).

Glass over a filtered layer reads its filtered picture, what it paints:
the filtered texture it is drawn from, whole; drawn in tiles, through the
same stored intermediate (D75): each cell's input is the layer's picture
over the cell, cut by the layer's corners and filtered by the layer's
filter in ONE job — the job the layer in one texture runs, in its lattice
(the texel grid from the corner of the region it filters; the corner mask
moved by whole texels only, `CornerMask::translated`, so every texel keeps
the coverage it has in one texture, bit for bit) — and STORED (the 8-bit
rounding the filtered texture makes); the pane's own blur and filter then
read that store, as they read the filtered texture. The chain composed of
both (the layer's filter, then the pane's) only sizes the cells: their
reach, gutter and reduction blocks, over the filter's extent, on the
layer's texel grid. Until D75 the cells were cut alone (a store of the cut
picture the one texture never makes) and read through the composed chain
(no store of the filtered picture where the one texture makes one): two
rounding differences, 1 step on the software backend and 2 on wgpu, which
the test allowed as 1. Now tiles equal one texture byte for byte, at whole
layer places, a fractional pane, translucent filters and repeated chains
with blurs and shadows (`tests/filter_tiles.rs`
`glass_over_a_rounded_filtered_layer_matches_one_texture`, software, Intel
and llvmpipe; AMD pending), with the layer at fractional places too. (Those
needed D87: a resting layer's composited origin snaps to the device grid
under `PixelSnap::LayoutOnly`, and one texture records its content `BLEED`
texels in, so the image moves with the snap; its tiles recorded the
content at the unsnapped layout place, a fraction of a texel off, up to 141
steps at the edges on the software backend. Tiles now record it where one
texture does: `Cached::record_tiles_counted`; `tests/filter_tiles.rs`
`a_tiled_layer_at_a_fractional_place_matches_one_texture_and_the_model`.)
The cost: within the measurement's noise on every backend (the store
replaces the old cut's store), see `known-issues.md` "D75". Glass over a filtered plane of a context reads the
plane's filtered picture. The same from the first frame on, whatever the
draw: a planning pass notes nothing for glass, so a frame that reuses a
group surface around the layer keeps what its last draw noted
(`tests/filters.rs`, from the differential harness's seeds 2 and 29;
`tests/filter_tiles.rs` for corners in tiles).

Against the independent true Gaussian (`tests/frosted_compat.rs`): the
former kernel was off by up to 48 steps at a source's edge (it extended
edge texels outwards) and 2.7 steps two standard deviations inside; the
shared kernel is within 0.94 steps.

### Canonical glass (D56, D44 points 1–4)

Glass reads its source in the reader's DEVICE lattice (the device pixels
of the target the pane is drawn into, from their origin). Where the
source's texels are not that lattice's (a fractional, scaled or turned
placement, a supersampled source), `node/glass.rs` `canonical_glass`:

1. samples the source into the lattice: its texture composited at its
   placement into a window of the window's device grid (`record_in_grid`),
   with the source read's kernel (a snapshot read: the reader's, D43; a
   live read and `frosted`: the one the source is composited with, as the
   grid's `render_source` draws it);
2. stores it once (8 bits);
3. filters it there, the chain resolved in device pixels and the
   reductions anchored at the lattice's origin (`FrostPlan::job_over`);
4. hands the filtered picture to the backend's glass draw, placed on whole
   device pixels with an exact `f64` map, so the pane reads it as a
   whole-texel copy (D52.3) through its usual mask: its map, corners and
   one-pixel edges.

The derivative is shared and cached, as the old one was: per (source,
chain, kernel, device scale), over the source grown by where the chain
draws (and two transparent texels), re-made only when the source is
rasterised again or placed elsewhere. Moving, turning or stretching a pane
costs no filtering. Past one texture it is cut to the pane's device box
(keyed by the box too). Region and whole agree texel for texel (the strict
`filter_tiles` and `filter_resources` assertions). Where the old order is
the canonical one — the source on the device lattice at its recorded scale
— the store's derivative is kept (D57.0: anchored at the device lattice's
origin too). Glass in a recording, and glass over a tiled layer's cells,
keep the store's order (known-issues).

For a standalone Frosted snapshot on the composition-run path, a plain
window-anchored blur can retain the complete source and spill within the
named derivative budget. Its final pane mask can move, resize or fade
without changing that filter input. A pane-sized derivative can require a
new filter pass when its sampling region changes. The CPU and GPU
counterparts in `tests/frosted.rs` check both the filter work and the pixels.

Evidence: `tests/glass_reach.rs` (`frosted` against the grid at whole and
fractional places, and at scales 1, 1.25 and 2 for moved, scaled and turned
sources with each kernel), `tests/glass_order.rs` (an independent model of
the canonical order; glass before D56 read 188 where it gives 78–79 on
wgpu). D91's interim routing is removed.

## Animation

Lists interpolate function by function where they correspond (Filter
Effects 1 §14.1), the missing ones padded with identities; otherwise they
switch on item 3's discrete timeline. Structured springs per leaf;
shadow colours in a chosen space; amounts clamp before interpolation, the
used value clamps after.

## Evidence

The arithmetic, measured (`animate/src/filter/tests.rs`,
`animate/tests/filter_*.rs`, `filter_reference`): kernel weights against
the reference within 0.47 of the derived `f64` rounding bound (σ 0…5000);
each accuracy level's worst case over all inputs at 0.53–0.80 of its
constant; the requested variance kept to 1e-6 relative at every phase;
σ 1e3…1e38 with at most 317 reduced taps; extreme blurs (σ 1e3…1e20)
against the reference's block response within 2.2e-4 relative; chains with
high gains after a blur within their `error_bound()` (worst 0.077 steps).
The tests:

| What | Test | Result |
|---|---|---|
| functions and chains vs the `f64` reference | `animate/tests/filter_reference.rs`, `filter_chains.rs` | within each plan's bound |
| browsers | `animate/tests/filter_browser_vectors.rs` | Chromium to rounding; Firefox 1 step (2 on one case, unexplained, C7) |
| rendered, both backends | `texture_cache/tests/filters.rs` | GPU = CPU within 1 step, all 3 adapters |
| the shader's `f32` passes | `texture_cache/tests/filter_parity.rs` | GPU = CPU bit for bit before the store, all 3 adapters (D1) |
| compiler algebra | `texture_cache/tests/pairwise_sum.rs` | guarded sums, `divide`, `matrix_row` = CPU bit for bit; plain `/` up to 2 ulp off on RTX 3050 and Iris Xe |
| a filtered group at rest | `tests/filters.rs` `a_filtered_group_records_once_and_follows_changes` | surface recorded once, retained = fresh after each change |
| past one texture | `tests/filter_tiles.rs` | whole = tiles byte for byte within each backend; separate analytic probes derive each backend's stored/composited bytes |
| backdrop | `tests/backdrop.rs` | mirror probe, roots, opacity, prefix, reference; turned pane exact |
| 3D backdrop | `tests/backdrop_3d.rs` | per-piece prefixes exact; GPU = CPU within 1 step off the planes' outlines |
| glass | `tests/frosted_compat.rs`, `glass_cache.rs` | within 0.94 steps of the true Gaussian; cells = whole, byte for byte |
| glass over a filtered layer | `tests/filters.rs` | the layer's painted colours within 1 step, frame 1 on, 12 ways of drawing it; no re-blur at rest |
| a filtered plane of a context | `tests/layers.rs` | its shadow drawn in the context, a press on it reaches the plane behind |
