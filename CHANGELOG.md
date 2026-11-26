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

### Changed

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
  its renderer's own scale to `iced_animate`, so windows at different
  scales no longer snap to the last presented one.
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
  the differential sweep) failed renderer creation. On by default;
  `LUMINATE_GPU_PERMITS` sets the device slots (default 48, or `off` to opt
  out), `LUMINATE_GPU_VRAM_MIB` the memory (default 3 072 MiB, or `off`),
  `LUMINATE_GPU_DEVICE_MIB` what a device is expected to use (default 32);
  a heavy test builds its renderer inside `testing::gpu_permit::with_device_mib`
  (or its file's helper inside `weighted`, by test name; the heavy tests
  here carry their measured use, up to 3 200 MiB for `lod`'s perspective
  group, which so runs alone),
  a test requesting its own device holds `testing::gpu_permit::acquire()`
  (`tests/shader_algebra.rs` does). `LUMINATE_GPU_PERMIT_TIMEOUT` bounds a
  wait (default 30 min, then a panic naming the cause) and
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
