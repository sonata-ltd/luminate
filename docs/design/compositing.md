# Compositing, Clipping and Masking

CSS `mix-blend-mode`, `isolation`, `clip-path`, and `mask` on both the wgpu and
tiny-skia backends, with backend-free types, reference arithmetic, analytic
clip rasterisation, and animation in `iced_animate::compositing`.

## Current architecture

- **`animate/src/compositing/`:** the authored values and backend-free
  arithmetic, public as `iced_animate::compositing` (and re-exported from
  `iced_texture_cache` and `iced_luminate::widget::compositing`):
  - `blend.rs`: `BlendMode` (all 16 W3C CSS Compositing 1 §9–11 modes),
    `Isolation::{Auto, Isolate}`, discrete `Interpolate` (switching at `t = 0.5`),
    bitwise equality/hashing, and exact `f64` reference blending and
    Porter–Duff `source-over` compositing (`composite_srgb_premul_f64`) in
    premultiplied gamma-encoded sRGB.
  - `clip_path.rs` + `raster.rs`: `ClipPath`, `ClipShape` (`Inset`, `Circle`,
    `Ellipse`, `Polygon`, `Path`), `Inset`, `ShapeRadius`, `FillRule::{NonZero,
    EvenOdd}`, `ResolvedClipPath`, exact point-in-shape hit-testing
    (`contains`, `contains_in`, plus `Transform::hits_clipped`), `Interpolate` /
    `Target` / `Playable` (smoothly interpolating matching shapes and
    switching discretely at `t = 0.5` on mismatch), and a zero-dependency
    analytic anti-aliased coverage rasteriser.
  - `mask.rs`: `MaskList`, `MaskLayer`, `MaskSource` (`None`, `Image`,
    `Gradient`, `GradientMix`), `MaskMode::{Alpha, Luminance, MatchSource}`,
    `MaskComposite::{Add, Subtract, Intersect, Exclude}`,
    `MaskClip::{BorderBox, NoClip}`, `MaskRepeat` / `MaskRepeatAxis::{Repeat,
    NoRepeat, Space, Round}`, `MaskSize` / `MaskDimension`, `ResolvedMaskTile`,
    encoded-sRGB Rec. 709 luminance extraction (`mask_value_srgb_premul`),
    bottom-to-top Porter–Duff mask stack folding (`composite_mask_stack`), and
    `Interpolate` / `Target` / `Playable` (cross-fading incompatible gradients
    into `MaskSource::GradientMix`).
- **`texture_cache/src/mask/`:** single-channel alpha mask pipeline shared by
  both backends:
  - `mod.rs`: `MaskId`, `MaskHandle` (lightweight cloneable handle with an
    `Arc<()>` liveness token for frame-boundary pruning), and `AlphaMaskJob`
    (mask handle, size, sub-window origin, and semantic stamp).
  - `image_cache.rs`: bounded 64 MiB LRU `MaskImageCache` keyed by `image::Id`,
    storing decoded images as premultiplied gamma-encoded sRGB RGBA8 with
    bilinear sampling (`sample_bilinear_premul`).
  - `eval.rs`: `rasterise_combined_mask`, combining `ClipPath` rasterisation
    and `MaskList` evaluation (parallelised with `rayon` above 16,384 texels)
    into a single `u8` alpha buffer (`R8Unorm` texture on wgpu, `Arc<Vec<u8>>`
    buffer on tiny-skia).
- **`texture_cache/src/glass_graph/` + `context.rs` + `context_gpu.rs` +
  `shader/context.wgsl`:**
  - `PendingRun`, `RunOp::{Over, Glass { opacity, blend }, Blend { mode }}`,
    and `GroupMode::{BackdropPicture, FilteredGroup}` execute `mix-blend-mode`,
    `isolation`, and masked/clipped backdrop-filter groups uniformly via W3C
    Filter Effects 2 §2.1 Step 7 `source-over` compositing on both backends
    (including `Preserve3d` scenes and `iced/web-colors`).
- **`texture_cache/src/effect/` + `shader/effect.wgsl`:**
  - `FilterJob::with_alpha_mask` fuses `R8Unorm` / `u8` alpha-mask application
    into `fs_store` (`FLAG_ALPHA_MASK`) on wgpu and into the final store /
    streaming pass on tiny-skia, supporting single-pass, chunked, and
    streamed execution with zero seams.
- **`texture_cache/src/node/` (`picture.rs`, `render.rs`, `context3d.rs`,
  `tree.rs`) and `texture_cache/src/cached.rs`:**
  - `Layer::mix_blend_mode`, `Layer::isolation`, `Layer::clip_path`,
    `Layer::mask`, `isolates_blend_reads`, `MaskState` caching and eviction,
    hit-testing, and native-overlay suppression.

## Semantics baseline

Drafts pinned against the W3C CSS specifications:

| Spec | Used for |
|---|---|
| CSS Compositing and Blending 1 §5, §9–11 | `mix-blend-mode` (12 separable + 4 non-separable HSL modes), Porter–Duff `source-over` compositing equation, `isolation: auto \| isolate`, stacking/grouping behaviour |
| CSS Filter Effects 2 §3 | Backdrop Root rules (`mix-blend-mode != normal`, `clip-path`, and `mask` establish a Backdrop Root; `isolation: isolate` does not) |
| CSS Masking 1 §5, §6.1, §7 | `clip-path` shapes and hit-testing, `mask` layers, `mask-mode`, `mask-composite` (bottom-to-top folding), `mask-clip`, non-clipping of pointer events by `mask` |
| CSS Shapes 1 §2.2, §6 | `inset()`, `circle()`, `ellipse()`, `polygon()`, `path()`, `ShapeRadius` keywords (`closest-side`, `farthest-side`), shape interpolation rules |
| CSS Backgrounds and Borders 3 §3.4, §3.6, §3.9 | `mask-position`, `mask-repeat` (`repeat`, `no-repeat`, `space`, `round` with coupled-axis aspect ratio preservation), `mask-size` (`auto`, `contain`, `cover`, explicit) |
| CSS Transforms 2 §7.1 | Grouping properties (`mix-blend-mode != normal`, `isolation: isolate`, `clip-path`, `mask`) flatten `TransformStyle::Preserve3d` |

Readings (INTERP), extensions (EXT) and departures (DEPART):

| Kind | What |
|---|---|
| INTERP | All non-normal `mix-blend-mode` evaluations run in gamma-encoded sRGB per CSS Compositing 1 §9–11 on both backends, regardless of whether wgpu targets linear `Rgba8UnormSrgb` or `iced/web-colors` `Rgba8Unorm`. `BlendMode::Normal` preserves each backend's native `source-over` blending space. |
| INTERP | `isolation: isolate` isolates descendant `mix-blend-mode` reads (including on a root-level `Layer` directly over stock iced quads) and flattens `Preserve3d`, but does **not** establish a CSS Filter Effects 2 Backdrop Root (`Backdrop::root()` still reads through it). |
| INTERP | Non-normal `mix-blend-mode`, `clip-path`, and `mask` all act as grouping properties: they flatten `Preserve3d`, establish a Backdrop Root, disable the direct `box_shadow` fast path so shadows participate in the blended/clipped/masked group, and isolate descendant blending. |
| INTERP | `clip-path` clips both painted pixels and pointer hit-testing (in 2D, under `Morph`, and in `Preserve3d` with pass-through to rear planes) and suppresses native overlays whose anchor lies outside the clip shape. `mask` modulates painted alpha only and **never** clips pointer events or suppresses native overlays. |
| INTERP | `MaskMode::Luminance` evaluates Rec. 709 coefficients `0.2126·R + 0.7152·G + 0.0722·B` in encoded sRGB multiplied by alpha (`0.2126·r_p + 0.7152·g_p + 0.0722·b_p` on premultiplied samples), matching CSS Masking 1 / SVG 1.1 (`#808080 → ~0.502`, `#0000ff → ~0.0722`). |
| DEPART | `clip-path` reference box is always the layer's border box (`content_bounds`); CSS `margin-box` / `padding-box` / `content-box` / `view-box` keywords and SVG `<clipPath>` URL references are omitted. |
| DEPART | `mask-origin` is fixed to the border box; `mask-clip` supports `BorderBox` and `NoClip` (allowing outer shadows/overflow to be masked without border-box clipping). |
| DEPART | `MaskMode::MatchSource` resolves to `Alpha` for raster images and CSS gradients (no SVG `<mask>` element references). |
| EXT | `Layer::mix_blend_mode`, `Layer::clip_path`, and `Layer::mask` all accept `impl Into<Anim<T>>` bound at `Tier::Composite`, so animating them never re-records the layer's content texture. |

## Blend modes and wgpu encoded-sRGB transfer math

CSS Compositing 1 §9–11 defines every non-normal blend mode `B(C_b, C_s)` on
unpremultiplied gamma-encoded sRGB channel values `C_b, C_s ∈ [0, 1]`, followed
by Porter–Duff `source-over` compositing:

```text
C_out = (1 − α_s) · c_b + (1 − α_b) · c_s + α_b · α_s · B(C_b, C_s)
α_out = α_s + α_b · (1 − α_s)
```

where `c_b = α_b · C_b` and `c_s = α_s · C_s` are premultiplied encoded-sRGB
colours.

- **Exact separable edge cases:**
  - `ColorDodge`: `C_b == 0 → 0`; else `C_s == 1 → 1`; else
    `min(1, C_b / (1 − C_s))`.
  - `ColorBurn`: `C_b == 1 → 1`; else `C_s == 0 → 0`; else
    `1 − min(1, (1 − C_b) / C_s)`.
  - `SoftLight`: uses the W3C piecewise `D(C_b)` polynomial
    `((16·C_b − 12)·C_b + 4)·C_b` for `C_b ≤ 0.25` and `√C_b` otherwise.
- **Non-separable HSL modes (`Hue`, `Saturation`, `Color`, `Luminosity`):**
  implement W3C `Lum`, `Sat`, `SetLum` (with `ClipColor`), and `SetSat` in
  encoded sRGB using Rec. 601 luma weights `(0.30, 0.59, 0.11)` as mandated by
  CSS Compositing 1 §10.2.
- **wgpu linear vs `iced/web-colors` transfer (`shader/context.wgsl`):**
  - Under default gamma-correct rendering (`GAMMA_CORRECTION == true`,
    `Rgba8UnormSrgb` targets), `dst_tex` and `src_tex` carry premultiplied
    linear light upon hardware `textureLoad`. `blend_composite` unpremultiplies
    both `dst` and `src`, encodes each through the exact IEC 61966-2-1
    linear-to-sRGB transfer (`linear_to_srgb`), evaluates `B(C_b, C_s)` and the
    Porter–Duff composite in encoded sRGB, and decodes the resulting straight
    colour back via `srgb_to_linear` before premultiplying by `α_out` for
    storage into the sRGB target.
  - Under `iced/web-colors` (`GAMMA_CORRECTION == false`, `Rgba8Unorm`
    targets), the `is_linear` flag bit (`flags.z & 64`) is clear: `dst_tex` and
    `src_tex` already hold premultiplied encoded sRGB, so `blend_composite`
    operates directly in encoded sRGB with no transfer conversions.
  - On `tiny-skia`, `context.rs` evaluates the exact same premultiplied
    encoded-sRGB formula in `f64` via `composite_srgb_premul_f64`.

## `PendingRun`, `RunOp::Blend`, and `isolates_blend_reads`

Non-normal blend modes read the already-painted destination beneath the layer,
just as `backdrop-filter` reads the backdrop. Both features therefore share the
window/surface run scheduler (`glass_graph`):

- **`PendingRun` & `RunOp::Blend { mode }`:** whenever a layer paints with a
  non-normal `mix-blend-mode` (without `backdrop-filter`), its composite plane
  is tagged `RunOp::Blend { mode }` and submitted through `PendingRun`. On
  wgpu, `context_gpu.rs` snapshots the current target into `dst_tex` once per
  blended run segment and invokes `fs_composite` with `op == 7` (or blends
  directly inside `op == 1..=3` when `RunOp::Glass { opacity, blend }`
  combines `backdrop-filter` and `mix-blend-mode` on the same layer). On
  tiny-skia, `context.rs` blends straight against the target pixmap buffer.
- **`isolates_blend_reads(node, picture)` (`node/render.rs`):** returns `true`
  when `picture.effects.isolates_blending()` is set (`Isolation::Isolate`,
  `opacity < 1`, non-normal `mix-blend-mode`, `filter`, `clip-path`, `mask`,
  `border_radius`, live warp/morph) **and** any non-hidden descendant blends
  against its parent without an intervening isolating ancestor. Unlike
  `isolates_backdrop_reads`, it does not require an enclosing `Layer`: a
  root-level `Layer::isolation(Isolation::Isolate)` sitting directly over stock
  iced quads still allocates a transparent group surface so blended descendants
  compose against transparent black inside the group rather than against the
  quads behind it.
- **`Isolation::Auto` with no grouping properties** never forces an
  intermediate surface, so descendant `RunOp::Blend` planes flow directly into
  the enclosing run and blend with everything painted behind the parent.

## `ClipPath` and zero-dependency analytic scanline rasterisation

`animate/src/compositing/clip_path.rs` resolves every `ClipPath` against the
layer's logical border box (`content_bounds.size()`) into a
`ResolvedClipPath`:

- **Rounded-rectangle fast path (`inset()`, `circle()`, `ellipse()`):**
  `raster.rs` converts bounds and CSS-normalised elliptical radii to device
  pixels at `scale`, rejects rows/pixels outside the outer AABB to `0`, accepts
  the interior cross to `255`, and evaluates exact analytic elliptical
  rounded-rectangle coverage (`geometry::coverage`) only on curved/fractional
  boundary pixels.
- **Exact 24-bit fixed-point trapezoidal scanline rasteriser (`polygon()`,
  `path()`):**
  - Cubic Bézier curves are adaptively flattened to line segments within
    `FLATTEN_TOLERANCE_DEV_PX = 0.002` device pixels (~`0.5 / 255` coverage
    error).
  - For each pixel row, active edges are clipped to the row strip `[y, y + 1]`
    and accumulated as signed trapezoidal pixel areas in `i64` fixed-point with
    `FP_SHIFT = 24` fractional bits (65,536× finer than 8-bit `u8`, allowing up
    to `±2³⁹` accumulated windings without overflow).
  - Telescoping prefix sums produce exact per-pixel signed winding area, mapped
    to `[0, 1]` coverage by `min(1, |w|)` (`FillRule::NonZero`) or the periodic
    triangle wave `|w − 2·round(w / 2)|` (`FillRule::EvenOdd`).
  - Because every edge clips identically to each global device pixel cell
    `[px, px + 1] × [py, py + 1]`, rasterising a layer in arbitrary chunked
    sub-windows produces **bit-identical** alpha bytes along every chunk
    boundary with zero seams.
- **Degenerate / empty shapes** (`circle(0%)`, `inset(50%)`, polygons with
  `< 3` vertices, empty paths) resolve to `ResolvedClipPath::Empty`, filling
  the mask with `0` and rejecting every hit-test query immediately.

## `MaskList` sizing, tiling, luminance and compositing

`animate/src/compositing/mask.rs` and `texture_cache/src/mask/` implement CSS
Masking 1 §7:

1. **Sizing (`MaskSize`) & coupled-axis `Round` (`MaskRepeat`):**
   - `Auto`, `Contain`, `Cover`, and `Explicit(w, h)` follow CSS Backgrounds 3
     §3.9 using intrinsic image dimensions (or the border box when the source
     is a gradient with no intrinsic size).
   - When an axis uses `MaskRepeatAxis::Round`, its tile length is rounded to
     divide the positioning area into an exact integer number of tiles
     (`max(1, round(area / len))`). If the perpendicular axis is `Auto` and not
     `Round` while an intrinsic aspect ratio exists, the perpendicular length
     scales proportionally so aspect ratio is preserved.
   - `MaskRepeatAxis::Space` places `floor(area / len)` whole tiles with
     uniform transparent gaps; `Repeat` tiles infinitely from the positioned
     origin; `NoRepeat` samples a single tile and returns `0.0` outside.
2. **Premultiplied image caching & encoded-sRGB Rec. 709 luminance:**
   - `MaskImageCache` decodes `Handle::Rgba` directly and `Handle::Bytes` /
     `Handle::Path` via `iced_graphics::image::load` (when the `image` feature
     is enabled), premultiplying straight RGBA8 in encoded sRGB once on load
     and retaining up to 64 MiB LRU.
   - Premultiplied bilinear sampling ensures `MaskMode::Luminance` computes
     `L = 0.2126·r_p + 0.7152·g_p + 0.0722·b_p`, which equals
     `(0.2126·R + 0.7152·G + 0.0722·B) · A` and is completely invariant to the
     hidden RGB values of transparent neighbours (zero dark fringes).
3. **`MaskClip`:**
   - `MaskClip::BorderBox` returns `0.0` outside `[0, w) × [0, h)` in local
     border-box coordinates.
   - `MaskClip::NoClip` evaluates the mask across the full layer extent
     (including outer `box_shadow`, `text_shadow`, or `filter` overflow).
4. **Bottom-to-top `MaskComposite` folding:**
   - Layers in `MaskList` are ordered top-to-bottom (matching CSS) and folded
     bottom-to-top into a single scalar mask `dst ∈ [0, 1]`:
     - `Add` (`source-over`): `src + dst · (1 − src)`
     - `Subtract` (`source-out`): `src · (1 − dst)`
     - `Intersect` (`source-in`): `src · dst`
     - `Exclude` (`xor`): `src · (1 − dst) + dst · (1 − src)`
   - A `MaskSource::None` entry contributes `0.0` at its slot in the stack (so
     `Add` preserves lower layers while `Intersect` zeroes them).
   - When both `clip_path` and `mask` are active on the same layer,
     `rasterise_combined_mask` multiplies their coverages into one combined
     `u8` alpha mask.

## Backdrop-filter `source-over` compositing and masking

Per W3C Filter Effects Module Level 2 §2.1 Step 7 (and W3C CSSWG #14720 / FXTF
#53), every `backdrop_filter` group — whether reading `Backdrop::root()` or a
named source, and with or without a post-filter, `clip_path`, or `mask` —
composites its premultiplied result over the destination via `source-over` (or
CSS Compositing 1 §9–11 `mix-blend-mode` when non-normal):

- **`GroupMode::BackdropPicture` (`op == 2`):** forms `value = m · P + r · (1 − P.a) · F`
  and composites `src = opacity · value` over `dst` (`src + (1 − src.a) · dst`).
- **`GroupMode::FilteredGroup` (`op == 3`):** composites the post-filter group
  picture `G` (already masked by any `clip_path` and/or `mask` via
  `FilterJob::with_alpha_mask`) with `value = m · G` and `src = opacity · value`
  over `dst`.

Because every glass operation uses premultiplied `source-over` (never
destination-knockout replacement), transparent filtered backdrops (such as
`backdrop-filter: opacity(0)` or `filter: opacity(0)`) and regions outside a
`clip_path` or `mask` naturally have `src.a == 0` and leave `dst` completely
untouched with zero clear-colour holes. Isolation layers likewise pop back onto
their parent via standard premultiplied `source-over` without a separate keep
buffer.

## `R8Unorm` `MaskHandle` / `MaskState` caching and chunking

- **GPU & CPU storage:** on wgpu, each mask uploads once as a compact
  single-channel `wgpu::TextureFormat::R8Unorm` texture (1 byte per texel,
  zero format-conversion overhead, 4× smaller than RGBA8); on tiny-skia, as an
  `Arc<Vec<u8>>` slice.
- **`MaskState` (`node/tree.rs`) & semantic stamp (`alpha_mask_stamp`):**
  every `Node` owns a `MaskState` holding `whole` and `chunks` (keyed by chunk
  texel bounds `[x0, y0, x1, y1]`). Each slot caches a semantic hash of
  `(clip_path, mask, content_bounds, region, target_rect, scale)` —
  deliberately **excluding** content generation, transforms, opacity, filters,
  and box shadows — so content repaints and unrelated animations reuse the
  uploaded mask with zero CPU re-rasterisation or GPU re-upload.
- **Eviction:** dropping a `MaskHandle` releases its weak liveness token, and
  backend stores prune dead mask entries at the start of the next frame
  (`begin_frame()`). `Node::release_single` and `Node::release_unused` call
  `mask_state.clear()` as soon as a layer drops its `clip_path` and `mask`.
- **Oversized / chunked layers:** when a filtered or masked layer exceeds
  `max_texture_size` or runs under `Strategy::Tiled`, each output chunk builds
  its own `prepare_chunk_alpha_mask` (or streams matching mask bytes on the CPU
  streaming fallback) on the exact same global device texel grid, guaranteeing
  seam-free parity with whole-layer execution.

## Hit-testing and native-overlay contract

- **`Layer::clip_path`:**
  - `VisualEffects::hit_test_clip_path` checks `clip_path.contains_in(point,
    content_bounds)` in layer-local space after inverse 2D, `Morph`, or 3D
    perspective projection.
  - Inside `Preserve3d` scenes, a click outside a front plane's `clip_path`
    passes cleanly through to planes behind it.
  - Host code performing hit-testing outside `Layer` can call
    `Transform::hits_clipped(rect, point, &clip_path)` directly in
    `iced_animate`.
  - Native iced overlays (such as `pick_list` dropdown menus) whose anchor
    bounds do not intersect the active `clip_path` are suppressed for both
    painting and input, and restored automatically when the `clip_path` moves
    back over the anchor.
- **`Layer::mask`:**
  - Never clips pointer events: transparent masked regions still deliver clicks
    and hover states to the layer's content (CSS Masking 1).
  - Never suppresses native overlays.

## Tolerances and known limits

- **Blend accuracy:** all 16 `BlendMode`s match `composite_srgb_premul_f64`
  within `<= 2 / 255` per channel across opaque, extreme (`ColorDodge(0, 1)`,
  `ColorBurn(1, 0)`), `opacity: 0.5`, and translucent-backdrop cases on
  `tiny-skia`, default linear `wgpu`, and `iced_wgpu/web-colors`.
- **Chunked parity:** tiled/chunked blended, clipped, and masked layers agree
  with whole-layer renders within `<= 1 / 255` across chunk boundaries.
- **Mask image decoding:** `image::Handle::Rgba` works in all builds; encoded
  `Handle::Bytes` and `Handle::Path` require the `image` feature on
  `iced_texture_cache` (otherwise a log-once warning is emitted and the mask
  layer evaluates as transparent).
- **Decoded mask cache cap:** `MaskImageCache` retains up to 64 MiB LRU; images
  larger than 64 MiB still decode on demand without evicting the cache.
- **Reference boxes:** CSS `clip-path` and `mask-origin` use the layer's border
  box (`content_bounds`); SVG `<clipPath>` and `<mask>` URL references are not
  implemented.
