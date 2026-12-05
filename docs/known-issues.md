# Known issues

Item 4 release validation covers TinySkia, Intel and llvmpipe. AMD results
and pending labels in the round histories record earlier checkpoints.

## Open, by design: content changes a layer cannot see

A layer records its texture again when its content's widget tree changes
shape (another widget, or another number of children, above the layers it
holds). iced gives every widget without state one tag, so replacing such a
widget by another with as many children keeps the shape; like a paint
change (a new colour), that must be told (`TextureCache::invalidate`).
`tests/differential.rs`, `a_layer_whose_content_changes_shape_records_it`.

## Open: far-grid limits (D15, D21, D53)

Glass Reader admission accounts for logical RGBA8 area and planning data
before grid enumeration, with a 512 MiB budget per run at the tile and
dependency-plan stages. The GPU named-snapshot prepass checks texture
dimensions and accounts for both the result and class surfaces before
allocating. Snapshot raster preparation builds CPU sampling stencils one
replay window at a time. Admitted work retains exact filter reach and tile
coverage. Peak memory also depends on filter intermediates, GPU storage
halos and cache residency.

Within one renderer, `Backdrop::of` snapshot reads (cross-scene, D11, and
feedback, D8) and `Frosted` (D20) read the same immutable, source-owned
frame-boundary snapshot (D19; see `docs/design/filter.md`, "Source-owned
snapshots"). Draw order does not select a live current-frame texture; a
source with no completed frame reads transparent, and a changed version is
adopted at the next boundary. Cross-renderer/window transport (D15) and
explicit Pane/Window/Desktop source mapping (D21) are built: a publishing
window binds its renderer with `publishing`, readers name it with
`with_publisher` and `with_mapping`, and an explicit `PublicationScope`
supplies `wakes`/`wake_task` when independently constructed compositors must
share a domain. Completed multipart versions publish atomically; the reader
keeps the last complete version while a newer transfer is incomplete. Still
open:
- FIXED: a 3D context-root snapshot retains the scale at which its projected
  pixels completed. A reader already at another window scale consumes that
  immutable extent first, then adopts the new-scale publication as one
  coherent content/placement pair
  (`cross_scene::context_snapshot_survives_reader_scale_change`, CPU and
  the ignored GPU target).
- **Snapshot partitions at a fractional scale (D25/D28): recording and
  explicit reads FIXED.** Every part of a snapshot is
  recorded in the snapshot's one device grid
  (`TextureRenderer::record_in_grid`), so on tiny-skia, AMD and llvmpipe
  every partition (tiles of 128 and 200, copy-on-write, transitions, the
  parts path past the limit) stores exactly the texels of one texture
  (`snapshot_tiles` `every_partition_holds_the_texels_of_one_texture`).
  The glass-against-grid gap of 113 (a pane's backdrop shown over the
  whole texel its box ends in) is fixed: the backdrop is cut to the box as
  glass is. The wgpu read differences D42 found are FIXED (takeover 23):
  a snapshot in one texture was read through the hardware's filtering
  and its parts texel by texel (1 step at 1.25), and the grid path read it
  through the adapter's tier (Catmull-Rom on AMD) where glass reads it
  bilinearly (up to 26). Every snapshot read is now texel by texel
  (`draw_snapshot`), with the reader's own quality since takeover 24
  (D43); `gpu::copy_on_write_equals_a_full_copy` passes on AMD and
  llvmpipe, for bilinear and Catmull-Rom readers. Still OPEN:
  - FIXED (D44/D56): glass and the grid use the snapshot reader's quality
    in one canonical device lattice. Glass resamples the snapshot with
    that kernel before filtering, then reads the result bilinearly. Whole
    snapshots and multipart snapshots share the same logical read map,
    half-open ownership and source frame; moving or repartitioning storage
    does not change the sampled picture.
  - What `iced` rasterises itself into a part (a live display list's
    quads, text, meshes) is placed through its own `f32` transformation
    and is not covered.
  - The other per-tile `f32` origins: group surfaces (in one texture and
    in surface tiles), surface tiles, glass cells, filtered chunks, a
    pane's grid backdrop and a 3D pane's backdrop are now recorded as
    windows of their logical target's texel grid (D44 P1, takeover 25,
    `node::record_window`; `tests/partition_lattice.rs`). Not covered:
    a window that is off its target's grid or past `2^22` texels from its
    origin, which is still recorded from its own corner (`grid_offset`);
    `Mirror`'s pane box (D47); a layer's own tiles (`cached.rs`).
  - **Known limit (D53, Q-R8 deferred): past `2^22` texels from a
    target's origin `record_in_grid` falls back** to recording a window
    from its own corner (`grid_offset`), and past `2^23` texels pixel
    centres are not representable in `f32`, so `record_in_grid` loses up
    to half a texel there. Rebasing every primitive of a recording on
    integer anchors (Q-R8) is deferred by the user; until then partition
    invariance holds only within `2^22` texels of the target's origin. The
    read object (`read::ReadMap`) has the same bound for `pixel − L`.
  - FIXED (D48, takeover 26): on wgpu a group surface in one texture was
    read through the hardware's bilinear filtering and its tiles texel by
    texel (1 step apart). Both are now read texel by texel through the
    explicit sampler at the composite's quality; one texture, tiles of
    every side, a rotated and scaled group and frames moving between one
    texture and tiles agree byte for byte on AMD and llvmpipe
    (`partition_lattice`). Each device pixel finds its texel through the
    read object (`read::ReadMap`, takeover 28) rather than the shader's
    normalised `uv`, which landed a hair off texel centres and flipped
    rounding ties (llvmpipe `glass_reach` went from 1 to 2 steps); a
    whole-texel copy is taken only where the `f64` map is exactly an
    integer translation at unit scale (D52.3, no tolerance). Cost, whole-frame wall clock (no GPU
    timestamps yet, D46): within noise on AMD; on llvmpipe +4 to +9 ms
    (Bilinear) and +26 to +43 ms (Catmull-Rom) a frame for a 1500×1100
    surface (question D52).
  - FIXED (D50, takeover 26): a pane over a named source drawn into a
    recording its owner placed this frame now reads in its grid (Q-R1),
    byte for byte with a pane forced there, at every scale. Glass there
    had mixed two frames (up to 120 steps) and, read stale, made a
    cross-scene cycle look settled: under the correct read the cycle
    `A ↔ B` splits into two chains that never mix, and where they start
    from different colours the window alternates between two frames for
    ever (a period-2 orbit at 1/255, D12's "runs on"); where they start
    alike it settles (`cross_scene`).
  - FIXED (D49, takeover 26): a group moved by its layout alone kept its
    members' attachments, whose clip (a stock `Stack`'s layer over the
    group's box) stayed where the group was: an overflowing member was
    cut at the old edge (up to 127 steps). A layer laid out elsewhere
    than its members were joined for joins them again that frame
    (`Layer::joined_for`); nested groups alike.
- A copy-on-write tile record costs nearly a whole-source draw on
  tiny-skia (measured, D24: answered, not built), so tiles pay only when
  little of a source past one texture changes.
- **Closure at N + 1 (D31, built in takeover 18): limits from code
  reading, not tested.** A source whose widget state leaves the tree is
  kept for its renderer's next boundary only. Two edges remain:
  - With no layer drawn in a later frame of that window, no boundary
    runs, so the node stays kept until one does (or the renderer drops).
  - A widget state dropped during a draw (after that frame's boundary)
    rather than in the build would close one frame later.
  No widget in this workspace is known to drop layer state in a draw;
  that was not audited.
- **Settling frames (D32 takeover 19, D34 takeover 20, D35 takeover 21):
  limits.** `iced_animate::settle` asks for one frame after a frame that
  drew something soft-edged as moving (see `docs/design/filter.md`). The
  window's root asks (`settle::root`, put around every view by
  `iced_luminate::application`/`daemon`; an `iced_animate` `Host` at the
  top of a view is one too). It counts as work, conservatively, every
  event its interface receives, a view built anew between frames, a
  message the application processed between frames (the entry points'
  `update`), and the last update pass's `NextFrame` or reached `At`.
  Known limits (paths below are in the iced 0.14 sources Cargo.lock pins:
  `iced_winit` 0.14.1 `src/lib.rs` unless said otherwise):
  - **a root is required** (D38): a window started from
    `iced::application` with neither `settle::root` nor a `Host` around
    its complete view draws no settling frame (asks go nowhere;
    under-settling, never an extra frame). The first such ask on a thread
    is warned about once (`log`), naming the fixes, and counted
    (`settle::unserved_asks`). Layers and bare shapes no longer schedule
    settling on their own (migration note in `CHANGELOG.md`). A root
    *enables* the mechanism; it does not remove the limits below, and
    settling is complete only for what the root can observe;
  - **one outermost root over the complete view** (D40, D41): a `Host` or
    root wrapping only part of a view serves only that part. Two roots of
    one window side by side each serve their own part (neither is taken
    for the window's; under-settling only, the bound holds); roots keyed
    by the window's id that do so are warned about once and counted
    (`settle::duplicate_roots`). Roots without an id
    (`iced_luminate::application`'s, a host's) cannot be told apart
    reliably in stock iced: side by side they are not diagnosed. Fix:
    wrap the complete view in one `settle::root` or one top-level `Host`
    (the entry points do);
  - **redraws the root cannot observe**, each drawn as settle-only when
    nothing observable came with it (its settling asks dropped; they
    change no content a settling frame would complete, except as noted):
    - `RedrawAll` (`window::redraw_all`, l.1682-1685): redraws every
      window, tells no interface;
    - a failed present: `Outdated`/`Lost` reconfigure and redraw the
      window (l.997-1021), other errors redraw every window
      (l.1022-1036); `iced_texture_cache`'s compositor uses `Outdated` on
      a scale mismatch (`compositor::skip_mismatch`), whose scale change
      is itself observed (the resize relayout builds the view anew,
      l.790-812);
    - a system theme change: `WindowEvent::ThemeChanged` is not converted
      into an interface event (`src/conversion.rs` `window_event`), and
      the window redraws itself from `window::State::update`
      (`src/window/state.rs:178-186`; `NotifyTheme`, l.1721-1742, does
      the same for every window): the theme changes colours, not the
      layout settling depends on;
    - the first frame (`StartCause::Init`, l.718-721) has nothing before
      it: always ordinary;
    - requests by widgets outside the root: under devtools (iced's
      `debug` feature, `iced_devtools` `src/lib.rs:304-312` wraps the
      program's view in its own widgets), or a root not at the top of the
      view;
    - a timed request fires (l.724-734) by the deadline the root read
      from its window's shells; a deadline in a widget outside the root
      is the case above;
  - **messages from widgets**: a message a window's frame produced is
    processed in that frame (l.864-875) and redraws every other window
    (l.902-911): work for those, the frame's own doing for its window.
    A message left over after the three passes (l.844) is processed after
    the frame was drawn (l.1215-1255): work for every window, as in iced;
  - **the window id**: `iced::application`'s view is given no window id
    (`iced` `src/application.rs:136-141`), so `iced_luminate::application`'s
    root is identified by its widget state alone (iced keeps it per
    `window::Id` and drops it with the window); a daemon's roots are keyed
    by the id too;
  - **an overlay capturing `RedrawRequested`** skips the root for that
    pass (`iced_runtime` `src/user_interface.rs:314`): its relay serves
    the asks instead (unit-tested, no overlay in the workspace does it);
  - **the `Outdated` edge (Q5)**: a redraw whose last pass ends
    `user_interface::State::Outdated` (widgets invalidated on
    `RedrawRequested`) makes no request at all (l.961-969 handle
    `Updated` only), so its settling ask is lost with it; iced's own
    request is lost the same way. None in the workspace does it (not
    audited);
  - **widgets outside the root**: the entry points wrap the complete view
    of every window; the only widgets iced places outside it are its
    devtools' (above), which luminate cannot move inside;
  - only the last update pass of a frame counts (Q4), as iced keeps its
    request only: an ask made in an earlier pass alone is dropped (a
    `Shape` asks in every pass until it draws);
  - on wgpu, a layer predicts a soft record from a `Shape` inside that
    says so, or from its last pass. A non-`Shape` widget that is soft-edged
    only sometimes, in content whose last pass was crisp, is not
    predicted; none is known in this workspace (not audited);
  - a `Shape` whose last draw is not current (inside a layer that does not
    record this frame, or drawn by no pass) asks only when its layer
    records; a bare `Shape` that is never drawn asks on every frame
    something else causes (one extra frame each, never a chain).

## Open, in progress (D71): composition runs and exact coverage are built but not yet the default

- **What exists.** The exact coverage core (`texture_cache/src/coverage/`,
  certified `f64` tier plus exact fallback), its independent reference
  (`coverage_reference`), composition runs (D93, `runs.rs`) evaluated by
  the 3D context evaluator on both backends, and the CPU certified context
  tier. `testing::composition_runs(true)` turns runs on; the edge reference
  tests that model the runs' contract switch it on themselves.
- **Why runs are still OFF by default (finish pass RUNSON, 2026-12-02).**
  The `wgpu` evaluator now meets the release target and keeps D72 (finish
  pass GPUK). What still fails only with runs on (software backend unless
  noted; each green with runs off):
  - Glass is not an element of runs (phase 4, D108): a pane drawn by
    `frosted` and the same pane drawn as a layer's backdrop differ by one
    step on translucent and rounded panes: `glass_reach` (5 tests),
    `partition_lattice reader_drawn_into_a_recording`, `differential
    a_named_mirror_matches_the_root` (1 px).
  - `backdrop_equivalence gpu_three_d_draws_as_flat` (wgpu only): one
    glass blur at rest in the 3D "glass over a backdrop pane" case.
  - `differential retained_equals_fresh`: a pixel the exact evaluator
    integrates (Sturm root isolation in `coverage::area`) took over five
    minutes in one seed's scene.
  - `lod levels_meet_without_a_seam`: 12 pixels on the row where two tile
    levels meet show a quarter of the neighbouring checker colour — the
    coarse level's area share now shows its prefiltered sample, which the
    ramps' full coverage hid. Not decided whether the test or the tiles
    change.
  - Not traced: `overflow_cut far_edges::*` (both backends, up to 13
    steps on the far rows), `seams a_tiled_layer_warps_and_morphs_as_one`
    (genie, 2 steps), `snapshot_tiles copy_on_write_equals_a_full_copy`
    (up to 56) and `every_partition_holds_the_texels_of_one_texture` (a
    gutter disagreement), `software_backend
    oversized_content_falls_back_inline_at_its_own_position` (white where
    the content is laid out).
- **Undecided pixels.** D111's explicit errors (an unproven multi-arc tie,
  the refinement guard, an allocation failure) are logged, counted
  (`testing::undecided_pixels`) and stored by the enclosure's upper store;
  never transparent. Route R2 (exponent lattices) is not implemented.
- **Cost.** The inclusion–exclusion is exponential in the number of planes
  whose corner ARCS cross one sub-pixel face (straight edges no longer
  count); never seen above a handful.
- **Shading box (D96).** A padded texture's transparent sampling gutter is
  part of the plane's picture (design §4.4), so two padded siblings meeting
  at a fractional edge in one run still show the gutter (191 for white
  over black). Which composites' padding is a pure gutter is not known at
  `draw_cached`; open.
- **Also open:** GATE F-R7 (perspective vertex inside an isolating
  interval; ends in the recorded refinement-guard stand-in) and F-R9 (γ = 0
  support handling, core vs reference).

## Fixed: real-window publication wakes

The D15/D21 production path is built and has headless public-widget coverage
for CPU↔GPU, independent devices, explicit mappings, positioned flat and 3D
sources, multipart transfer, closure/recreation and per-renderer versions.
The source-local origin is the authored layout box, not its overflow/storage
corner (`positioned_foreign_widget_maps_its_layout_origin_to_the_pane_origin`
and the context counterpart). Q11's per-renderer initial/rescale layout
controls pass on the available backends; a stock renderer's process-global
scale fallback remains compatibility, not a multiwindow exactness claim.

Once the publication scope is resolved, claims and reader lookups use the
window ID. An unscoped `Publisher::window` in a luminate daemon now finds
the window registered by its automatic scoped publishing root. The real
iced/Weston probe passes on Intel and llvmpipe through the luminate entry
point, through stock iced with explicit `PublicationScope::wakes`, and with
the negative wake control.

## Fixed (D84 by D56, build round): canonical glass; D91's routing removed
- Glass takes D44's canonical order itself (`node/glass.rs`,
  `canonical_glass`): the source is sampled into the reader's DEVICE
  lattice with the source read's kernel (the reader's for a snapshot read,
  D43; else the source's own, as the grid's `render_source` draws it),
  stored once, filtered there with the reductions anchored at the
  lattice's origin, and read by the pane as a whole-texel copy through its
  usual mask (map, corners, edges). The derivative is shared and cached per
  (source, chain, kernel, device scale), over the source grown by the
  reach (moving, turning or stretching the pane costs no filtering), cut
  to the pane's device box where that is past one texture. Where the
  source's texels lie on the device's at its recorded scale, the store's
  derivative is the same order and is kept (D57.0).
- D91's interim routing (`glass_order_differs`) is gone;
  `testing::unrouted_glass` is a no-op kept for the tests that name the
  path; `testing::canonical_glass_everywhere` forces the canonical branch.
- Green (fail-first with the branch off: glass 188 vs model 78–79 on
  Intel, the off-lattice `glass_reach` red on CPU and Intel):
  `glass_order` (both paths, CPU and Intel), `glass_reach`
  `glass_off_the_lattice_agrees_with_the_grid` (CPU, Intel). llvmpipe and
  AMD: see the build-round handback (AMD PENDING).
- `glass_order`'s source is now placed off the lattice by a transform: the
  layout place it used (37.5 device px) snaps to whole pixels since D87.
- Glass over a tiled layer (finish pass GLASS): canonical too, cut to the
  pane — the layer's tiles and members drawn as it composites them into the
  pane's lattice over its device box grown by the reach, stored, filtered
  there, copied (`node::glass::canonical_tiled`). Fail-first: `glass_reach`
  `cells_take_the_canonical_order` (a 500 px pane over a forced-tile layer
  moved 0.25 / 0.5 px) was 2 steps over 25–43 k px on CPU, 5–6 on Intel;
  byte-equal now, CPU and Intel. A source whose grown derivative is past one
  texture already took the pane-cut canonical derivative (`canonical_glass`).
  Still the cells' order (OPEN): a layer with a CSS filter (read as it
  paints, filtered in its own lattice), a live warp, and a pane whose
  derivative is itself past one texture; on the lattice the cells' order is
  the canonical one.
- A canonical derivative whose build fails (record refused, filter run
  refused) is not tried again until what it reads changes (GATE's GL-R4;
  `glass_reach` `a_failed_derivative_is_not_tried_every_frame`, fail-first:
  5 attempts over 5 still frames, now 1).
- Glass inside a recording (G5; fixed in the finish pass): a pane drawn
  into a layer's own texture or a group's surface takes the canonical
  order in that recording's texel grid, the source placed there through
  the recording's placement this frame (its owner's, or where it was last
  composited), and the source's placement read in whichever recording it
  was last placed inside (`record::Nesting::placed_in`). A recording holding
  glass notes what each pane read; it records again when that changes or
  becomes placeable — checked when it is about to record and at every
  frame boundary (`node::glass`). Before: placed as if the recording were
  the window, and drawn only when the recording was first made (19–139
  steps over ~4 000 px, both backends). `glass_reach`
  `glass_in_a_group_agrees_with_the_grid` and
  `glass_in_a_group_follows_and_settles` (CPU and Intel) green;
  fail-first with the re-record disabled.
  - Glass inside a layer is drawn under that layer's members (its own
    plane): a member source in front of it covers it, as the README's
    painting order says.
  - On its first frame a recording that has no placement yet draws its
    glass transparent, and records again the next frame.
  - OPEN: glass in a member layer whose source moves within the frame
    (and nothing redraws the member) follows a frame late: the member is
    composited from its texture and recorded again at the next boundary.
    A pane that reads its backdrop at composite time (phase 4) removes
    this.

## History (D84, takeover 38): glass over a source off the device lattice filtered before it resampled (wgpu: up to 109 steps)
- Glass filters its source in the source's own texels and resamples the
  result; the grid path (D44's canonical order) resamples into the device
  lattice, stores, then filters. On wgpu the resample averages in linear
  light while filters work on encoded values (D64), so a non-linear-in-
  light filter such as `invert` does not commute with it: at a half-pixel
  phase, a 240 | 0 red step reads 188 through glass and 79 through the
  grid (the f64 model: 78–79). On tiny-skia both work on encoded values:
  1 step. Seen in `snapshot_tiles` Surrounding at 1.25 (hidden there by
  D13's edge rule) and pinned by `tests/glass_order.rs`, RED on Intel and
  llvmpipe (AMD PENDING), green on the software backend.
- Interim (D91): a layer's named read (`Backdrop::of`) whose source, or
  published snapshot, lies off the device lattice is read in the pane's
  grid whenever its chain does anything or its kernel is not bilinear
  (`node::glass_order_differs`), so layers draw the canonical order
  (`glass_order`, `snapshot_tiles` strict at every scale).
- Still open until D56's canonical glass, and RED on purpose (not
  ignored):
  - `frosted()` has no grid path: off the lattice it keeps glass's order.
    `glass_reach glass_off_the_lattice_agrees_with_the_grid` (and its gpu
    twin) fails by up to 2 steps on the software backend and 4 on Intel.
  - `testing::unrouted_glass` (the routing off):
    `glass_order unrouted_glass_holds_the_canonical_order` gpu fails on
    Intel and llvmpipe, 109 steps.
- Cost of the routing: one pane re-filters in its grid on a source change
  (software backend, one pane: 1.4–2.2 ms against 0.9–1.2 ms a frame;
  unchanged sources cost the same). The overview uses no named reads, so
  the routing does no work there.

## Resolved (D92, takeover 38): llvmpipe drew a fractionally translated composite at a whole pixel
- By design: a CPU adapter's automatic quality tier is `Snap`
  (`filter::auto`), which puts composites on whole device pixels. A test
  that needs a fractional placement sets `filter_quality` explicitly.

## Fixed by D65 (takeover 36): glass over a whole derivative is read through the hardware's filtering (D56)

Since D65 every wgpu read, this one included, goes through the read object
and the exact sampler. `glass_reach` (`gpu_glass_agrees_with_the_grid`
included) is GREEN with it on Intel and llvmpipe (AMD PENDING); the
llvmpipe red described below no longer shows (D57.0's anchoring fix came
between). D56's canonical glass order and a strict `glass_reach` (no D13
edge rule) are not part of this. The history:

On wgpu a pane of glass over a source held in one texture reads its
blurred derivative at the projection's `uv` through the hardware's
bilinear filtering (8-bit weights), not through the shared read object
(`composite.wgsl` `read_point`) as every other texel-read composite and
the software backend do (D55.5). Measured (takeover 29, source scaled
by 1.01): up to 1 step at 1 942 px (AMD) and 2 steps at 32 470 px
(llvmpipe) from the same pane under `testing::exact_sampling`. Routing it
through the read object fixes that, but turns llvmpipe's
`glass_reach` `gpu_glass_agrees_with_the_grid` red (shadow at 20.25,
`Opacity(0.5)`: 1 step at 92 px past the source, 0 over its interior,
against the D13 criterion "past ≤ interior"), so it is not in the tree;
question D56.

## Fixed (takeover 31, D57.0): a group's named read was one step from glass

A layer reading a named source as a group (corners, opacity) was up to
one step from the same read as glass at whole positions. It was credited
to the group's extra composite; the D57.0 byte dump (CPU and AMD) showed
otherwise: the group surface equals the filtered backdrop byte for byte
(an identity composite never rounds), and the filtered backdrop differed
from glass's derivative by 1 step at 48 texels, for a blur whose
reductions halve (σ 6): glass anchored the halving at its source's corner
(device x 18), the pane's grid at its recorded input's (x −23), so the two
averaged texel pairs one apart. Both now anchor the reductions at the
device lattice's origin (`FilterJob::with_anchor`; the grid's input is
grown to whole reduction blocks): `tests/glass_reach.rs` is byte for byte
at whole positions for `Opacity` and `Corners` (outside the corner
squares) on CPU, AMD and llvmpipe. Glass over a source at any other
placement (fractional, scaled, turned) and glass over a tiled layer keep
the source's corner as the anchor: D56 (canonical glass) is not built.

## Fixed (D: luminate builds the software frame): stale or doubled quad shadows on tiny-skia

FIXED on luminate's side, stock iced unchanged (CHANGELOG, "the software
backend's quad shadows and text damage"; `texture_cache/src/tape.rs`,
`soft_present.rs`, `tests/tiny_skia_shadow_damage.rs`). What was seen,
and the `iced_tiny_skia` 0.14.1 defects behind it, which remain upstream
(an issue and a patch are written up, not filed):

On the software backend a quad's shadow (the primary button's glow, and
every other themed shadow) could be left behind where it was, doubled, cut
or drawn outside its clip; wgpu is not affected. Seen in the overview's
Gradients page (a piece of the Morph button's glow below the button after
scrolling) on the working tree and at the item 3 commit (2504116) alike;
not seen on wgpu (Intel Arrow Lake, llvmpipe). The cause is in
`iced_tiny_skia` 0.14.1 (the latest release), which luminate's software
compositor presents through:
- `src/layer.rs` `Layer::damage`: a quad's damage is its bounds grown by
  1, without its shadow, so a moved or changed shadow outside the quad is
  never redrawn;
- `src/engine.rs` `draw_quad`: the shadow is painted with no clip mask
  (`draw_pixmap(…, None)`), so a redraw of part of a quad paints the whole
  shadow again over pixels that were not cleared, and a shadow leaves its
  layer's clip even in a whole frame; and the quad is culled by its bounds
  alone, so a damage that meets only its shadow erases the shadow there.
Reproduced with `iced_tiny_skia` alone (a frame redrawn from its damage
against the same frame drawn whole). The same compositor has a third
defect, seen as a label ("Repeating" on the Gradients page) missing
after a scroll, at 2504116 and on the working tree, nondeterministically
(2 of 4 runs): `Layer::damage` pairs text items by index and maps both
items' bounds with the previous item's transformation, so when a
translated canvas text group is followed at its index by a label, the
label's damage lands elsewhere (here 548 px right and 75 px up) and the label is
never drawn. A resize (a full redraw) restored all of these.

Limits of the fix: a shadow whose image has no exact `f32` placement even
padded by 63 texels would be left to iced, unclipped, and logged
(`tape::exact_placement`; none exists for sizes up to 1 024 at the scales
tested, 0.5 to 4). Shadows inside a recording (a layer's texture) are
drawn the same way. Cost, measured in the overview on Xvfb (dev profile,
optimised; `log::trace!` "software frame handed over" and "software
present"), against the same build with `LUMINATE_STOCK_SOFTWARE=1`: the
hand-over takes a median 12 µs a frame against 10 µs on the Gradients
page (2 shadows, 8 layers against 5) and 31 µs against 24 µs on the
Buttons page (2 shadows, 5 layers against 1); the present's median (draw
included) is within the run-to-run spread (Buttons hover, 3 runs each:
1 053 to 1 360 µs against 1 217 to 1 314 µs). Whole-session CPU of the
stock binary and this one (6.6 to 9.3 s each) is dominated by machine
load and does not separate them.

## Open acceptance: oversized feedback (D8)

Feedback has no pane-sized history capture: its recurrence state is the
source-owned D19/D20 snapshot, already multipart past one texture. The
existing test covers a tiled 1,100-texel source with a small pane, resizes,
scale changes and delayed comparisons. The focused pane-and-source test past
the effective limit now exists. Its software and GPU paths complete the exact
whole/parts sequence and recurrence. The remaining acceptance assertion is
storage evidence: retain the real `SourceSnapshot` and verify its native
level-zero publication has multiple physical parts, each within the simulated
device cap (not the singular compatibility view). The target is
`feedback_lifetime::oversized_feedback_source_and_pane_are_partition_invariant`
(CPU and ignored GPU). This is a final proof gap, not a pane-sized-history
limitation or an ordinary oversized-content refusal.

## Design boundary, no known reproducer: unannounced feedback changes (D12)

Feedback (`Backdrop::of` reading a source that holds the pane) stops only at
an established fixed point (`docs/design/filter.md`, "Feedback (D8) and when
it stops (D12)"): the newest complete comparison is unchanged, all structured
source inputs stayed the same, no source texture is invalidated, and a frame
the feedback did not request causes one more request. CPU and ignored GPU
targets `differential::{feedback_settles, oscillating_feedback_runs_on,
feedback_windows_are_independent}` cover fixed points, non-fixed orbits,
delayed GPU comparisons and independent windows; `feedback_lifetime` covers
resize/scale changes, removal and restart.

The remaining hypothetical is a source whose pixels change without changing
any structured input, invalidating its `TextureCache`, or asking for another
frame, first drawn in the very frame the established fixed point stops. That
is outside the cache invalidation contract and has no known producer or test
reproduction in this workspace. It would be observed on the next frame drawn
for any reason. This is recorded as a diagnostic integration boundary, not a
known production defect.

## Open, by design: filter parity below the normal `f32` range

The wgpu filter shader equals the software executor bit for bit before
the store (`texture_cache/tests/filter_parity.rs`, all three adapters),
except possibly where a premultiplied channel or alpha is subnormal (below
`2⁻¹²⁶`): an adapter may flush subnormals to zero (Vulkan allows it), and
the shader's exactly rounded division (`divide`) hands such operands to
WGSL's `/`. Bytes decoded from 8-bit input are never subnormal; a filter's
intermediate would have to fall below `1.2e-38` for this to matter, far
inside the error bound's `2⁻¹²⁶` flush terms. Not tested on an adapter
that preserves subnormals in every stage.

## Open, unreproduced: sidebar tests spinning under the wgpu simulator

**Status:** open. Not reproduced, not explained, not fixed. Nothing below
shows it is environmental or that it is gone.

**What was seen (once, 2026-11-24).** During a full
`cargo test --workspace --all-features --no-fail-fast -- --include-ignored`
run *without* `ICED_TEST_BACKEND` (so `iced_test` picks wgpu), two tests in
`luminate/tests/widgets.rs` —
`a_vertical_sidebar_collapses_its_width_and_keeps_children_below_the_header`
and `a_horizontal_sidebar_collapses_its_height_and_keeps_children_right_of_the_header`
— ran for over 11 minutes, busy. No backtrace was taken then. Other work was
running on the machine at the time; what exactly is not recorded.

**What was tried without reproducing it.**

| Condition | Runs | Run time (median / p99 / max) |
|---|---|---|
| Widgets binary alone, at HEAD, 1–4 parallel lanes | 120 | 2–4 s, up to 27 s |
| The same binary at commit `fdfb375`, 2 lanes | 30 | 3–4 s |
| Full suite without `ICED_TEST_BACKEND`, external gdb watchdog | 1 | widgets 2.2 s |
| `tools/stress-widgets.sh`, unloaded: 4 lanes under gdb, 8 min | 100 | 18.9 / 27.9 / 27.9 s |
| `tools/stress-widgets.sh`, loaded: 4 lanes under gdb, 50 min | 380 | 30.6 / 59.5 / 63.6 s |
| One plain lane (no gdb) during the same 50 min, loaded | 2 595 | 0.99 / 2.26 / 6.13 s |

The load in the 50-minute run:
- **CPU:** a release build of the workspace (from `git archive fdfb375`, in
  a separate target directory) looping, with its `iced_*` artefacts deleted
  between builds.
- **GPU:** `texture_cache`'s gradient GPU tests (release) looping, on wgpu's
  default adapter; which adapter that was is not recorded. The NVIDIA GPU
  showed 1–6 % use.
- **Measured:** 1-minute load average 19–33; at least 24 GiB of memory stayed
  available.

No watchdog fired in any run. The one run the harness first reported as
failed had passed: gdb's thread messages had split libtest's summary line.
The harness now checks gdb's exit message instead.

**Per-test times.** These set the timeout below:
- **Plain, under load:** median 269 ms, p99 1.37 s, max 4.96 s.
- **Under gdb, under load:** max 54.6 s. The slowest are the tests that
  create a wgpu renderer while others do (the sidebar, focus and bubble
  tests). gdb slows thread and library loading greatly.

**Watchdog.** Every test in `luminate/tests/widgets.rs` arms a per-test
timeout (`luminate/tests/watchdog/mod.rs`). On expiry it does not just kill
the test. It writes the test's name, the elapsed time and a redraw counter
twice, two seconds apart, to the process's stderr, past libtest's capture.
It also writes each thread's CPU time over those two seconds, then fails the
process (exit 101) under `cargo test` and `ci.sh` alike. To classify a
capture:
- **Endless redraw loop:** the redraw counter keeps rising.
- **Spin:** the counter is still, with a thread busy.
- **Deadlock or wait:** the counter is still and every thread idle.
- **Starvation:** finishes eventually.

Under `gdb` with `LUMINATE_TEST_UNDER_GDB=1` the watchdog also interrupts
itself, so gdb prints every thread's backtrace. Attaching a debugger from
inside the process is not possible here: Yama's ptrace scope 1, and the
workspace forbids the `unsafe` a `prctl` would take.
- **Limit:** 120 s per test (`DEFAULT_TIMEOUT`), overridable with
  `LUMINATE_TEST_TIMEOUT_SECS`. That is about 24 times the slowest test
  measured plainly under load, and 2.2 times the slowest under gdb under
  load. The hang lasted over 11 minutes.
- `LUMINATE_TEST_TIMING=1` prints each test's duration.
- `the_watchdog_ends_a_stuck_test_with_diagnostics` checks the watchdog
  itself. It only spins when `LUMINATE_WATCHDOG_SELFTEST` is set.

**Reproducing.** `tools/stress-widgets.sh OUT_DIR [SECONDS] [LANES]` (a
committed dev script) runs the widgets binary without `ICED_TEST_BACKEND`
in parallel lanes, each run under gdb. It logs:
- every run's duration;
- every test's duration;
- load, memory and GPU use every 10 s.

It keeps the log of any run that timed out or failed, backtraces included.
Contention is the caller's to add, for example a parallel build and a GPU
test loop. Run it inside `nix develop`; set `GDB=` when no `gdb` is on
`PATH` (for example `nix-shell -p gdb`).

## Resolved: a minified group's corner on two tile partitions

**Status (2026-12-03):** both original cases pass their unchanged exact-byte
oracle on Intel and llvmpipe (focused logs geo272/273). The complete GPU
property no longer excludes cases 13 and 20. The focused regression is
`one_texture_or_tiles::corner_on_two_tile_partitions_on_wgpu`; its only
ignore reason is requiring a GPU adapter. This recheck establishes current
behavior, not which intervening geometry/sampling change fixed the old
failure. The historical observations and hypothesis below are retained.

**What is seen.** The property `assert_one_texture_or_tiles_never_changes_the_view`
compares a small group (half opacity) whose member, painting nothing, is
moved 40 units with the same group whose member is moved far, so that the
group is drawn in surface tiles over two different partitions. On `wgpu`,
two of its 24 seeded cases differ; on the software backend all 24 pass:

| Case | Moved | `unit` | Scale | Pixels differing (of 10 800) | First |
|---|---|---|---|---|---|
| 13 | up and left, `-8.9·10²²` each | 8 | 0.25 | 89 | (9, 9): 249 vs 255 |
| 20 | up and left, `-5.35·10⁸` each | 4 | 0.25 | 42 | (9, 9): 249 vs 243 |

(9, 9) is the pixel just outside the layer's top-left corner, which is at
(10, 10).

**Suspected cause.** The two surfaces start at different places: the
near overflow on the 16-texel grid (`aligned`), the far one in a window
whose blocks start at the layer's corner, which puts a tile corner on the
layer's corner. The level-2 texels near that corner are then read from
different tiles (and their gutters) in the two partitions. That would be a
tile-partition dependence at a tile corner, which `tests/seams.rs` does not
cover for group surfaces. Not confirmed: the root cause has not been
investigated.

## Fixed (review round, GATE): past level 4, a layer's tiles and its one texture minified apart

**Fix.** A layer the view minifies past level 4 anywhere (a tile it would
be drawn in needs a level above `EXACT_LEVELS`) is drawn in tiles whether
or not one texture holds it (`node::minified_past_exact`; `Cached::prepare`
records it in tiles while the plan says so, and in one texture again once
no draw needs it), as a minified group is drawn in surface tiles. Past
level 4 there is then one definition of a level — the tiles' bounded
assembly — and one texture is only read at levels where it and its tiles
agree. The other option, assembling tiles exactly from full resolution,
has no bound on a tile's work (a level-10 tile spans 2^20 full-resolution
texels a side), so it was not taken. `overflow_cut`
`a_layer_minifies_alike_past_level_four` (both backends, no longer
ignored) also checks that the one-texture layer is tiled past level 4
only. Below, what was seen before the fix.

**Status before the fix:** open, by construction; not changed in round 8.
Up to level 4 the same comparison runs and passes on both backends
(`a_layer_minifies_alike_in_one_texture_or_tiles`).

**What is seen.** A layer with no members, 1 749 units wide, is drawn from one
texture (`force_tiles` off) and in tiles (`force_tiles` on, past 1 024
texels). At level 5, these pixels differ by more than 2 levels on the software
backend:

| Scale | Pixels | First pixel |
|---|---|---|
| 0.75/32 | 89 | (17, 10): 216 vs 212 |
| 1/32 | 160 | (15, 10); 120 of them by more than 4 levels, e.g. (20, 10): 184 vs 176 |

`wgpu` has not been measured for these scales.

**Cause (from the code, not measured further).** One texture's level comes
from `mip`, which reduces all of the texture's texels exactly. A tile past
`EXACT_LEVELS` (4) is assembled from areas drawn `SUPERSAMPLED_LEVELS` (2)
levels finer than itself, then reduced, which keeps a tile's work bounded.
The two are different approximations of the same area average. Making
them agree means either reducing a texture's levels the way tiles are
assembled, or assembling tiles exactly; neither was decided.

## Open: glass over a minified tiled layer, cell levels a step apart on llvmpipe

`tests/glass_cache.rs`' `gpu::a_minified_layer_reads_alike_at_every_level`
(a 3 200 × 320 layer at a sixteenth, glass cut at 64- and at 512-texel
cells) asserts the two pictures equal byte for byte. On llvmpipe they are
not; on NVIDIA RTX 3050, Intel Iris Xe and the software backend they are.

- **Pre-existing**: measured at the item 3 commit (2504116, in a scratch
  worktree, 2026-11-27): 1 step on 2 bytes, blue channel — (30, 0) 188
  against 189, (73, 2) 194 against 193. The test had never run on
  llvmpipe before (the adapter script did not list `glass_cache`; it does
  now).
- With item 4 (glass on the shared kernel, derivatives at the source's
  resolution): 1 step on 4 bytes, at (47, 0), (19, 2), (30, 2), (60, 2);
  the same with the chain an identity (the derivative a copy of its
  input), so not the filter.
- The differing pixels are not at cell edges (8 to 56 texels from the
  nearest), in both directions: a rounding tie decided apart. **Cause
  unverified**: the read through the window is exact integer arithmetic
  (`composite.wgsl`'s `texel`), so the cell inputs themselves (each a copy
  of the layer's tiles, recorded at its own offset) are the next suspect.

## Open: a context plane against the same plane drawn flat, on wgpu

`tests/layers.rs`' `gpu::review_a_context_plane_matches_a_flat_one`
(findings 5–7: one rounded plane drawn through a 3D context against the
same plane drawn flat, within 8 steps) fails on two adapters at the item 3
commit (2504116, measured in a scratch worktree, 2026-11-27) and the same
way with item 4: NVIDIA RTX 3050, case 1 (radius 5, half a pixel to the
right), 12 steps at (11, 12); llvmpipe, case 2 (radius 8, scaled 1 × 0.3),
20 steps at (17, 48). Intel Iris Xe passes. Both at a rounded corner, where
the context's four coverage samples and the flat composite's analytic
coverage differ most. Cause not investigated; the test had not been part of
an adapter run.

The same class shows in `tests/backdrop_3d.rs`' GPU parity check, which
prints it rather than asserting it: a context with no backdrop drawn (the
code path before item 4) differs between the backends at (113, 113) by 11
steps on NVIDIA and Intel (not on llvmpipe); with backdrop filters, pixels
on planes' outlines — the context's own, and the stripes' plane's outline
magnified into a turned pane's backdrop — differ by up to 2 steps on NVIDIA
and Intel and by 34 on llvmpipe. Off the outlines the backends agree within
a step (asserted). On the outlines the test asserts the class's own bound:
at most one of four coverage samples resolved the other way, a quarter of
the contrast across the edge, plus a step. Measured, (difference − 1) /
contrast: 0.007 on NVIDIA and Intel, 0.161 on llvmpipe (34 steps at
(65, 119), across a contrast of 205: the stripes' plane's bottom edge drawn
into the pane's backdrop, an edge the window's border hides in the
control, which has no outline pixel past a step on llvmpipe).

Inside a plane too, without any backdrop: `tests/backdrop_equivalence.rs`
(the controls of its 3D-against-flat matrix, a flat-equivalent
`preserve-3d` context against the same scene drawn flat) measures a plane
at a fractional place holding a smooth picture (blurred stripes) 1 step
from flat at 39 px on NVIDIA, 2 steps at 1 647 px on llvmpipe, exact on
Intel and tiny-skia; and on tiny-skia, 1 step where a translucent plane's
blend lands on an EXACT half step (1 680 px of the opacity control). Since
takeover 32 (D59) the software context rounds each sample to 8 bits after
each plane, to nearest, as the GPU's multisampled target stores it, and the
resolve once; it no longer composites in `f32` and rounds once. Off exact
half steps it now draws as the flat path does (`tests/context_rounding.rs`,
0 of 384 px; 104 before); at exact half steps the context rounds up and the
flat path decides by its own arithmetic (648 down, 888 up of 1 536: not
tiny-skia's lowp `div255`, whose model misses every compared pixel). Open
as D61. Cause on llvmpipe not investigated. The matrix holds each backdrop
case to its control's divergence, never more.

## Fixed (takeover 36, D67 + D61): one exact blend for flat and 3D on wgpu

Every composite and 3D context on wgpu blends by `shader/blend.wgsl` (see
`docs/design/filter.md`, "One blend on wgpu"). `tests/context_rounding.rs`'
GPU cases (against an independent `f64` linear-light model: per-plane
blends, the 2/4 and 3/4 multisample rows, every stored byte, nested
translucent groups, the alpha half step; GPU 3D == GPU flat on fully
covered pixels) are green on Intel Arrow Lake and llvmpipe, red with the
old fixed-function blending (`testing::fixed_function_blend`).
**AMD: PENDING** (to run on nuc: `context_rounding` gpu::, and the A/B
sweep `scratchpad/i4/blend-ab.sh`).

A/B on one tree (exact vs `testing::fixed_function_blend`, every GPU
binary that composites, Intel; ten of them on llvmpipe): the exact blend
turns green `filters` and `frosted_compat` (each backend against its own
reference), `glass_tiles` (both adapters), `backdrop_equivalence`
`gpu_three_d_draws_as_flat` and `glass_cache` resizing (llvmpipe), red under
fixed function; and turns ONE test red:

Around it (takeover 37 resolved D70, D72 and the per-sample shading case;
see the next section):
- D72 FIXED: `backend` `wgpu::an_identity_composite_never_rounds`: an
  identity composite now copies the stored bytes (below).
- D71 (build round): the 3D context's edges are now pixel AREA, not 4
  samples (D71-3D). Flat and 3D agree at fractional edges once the flat
  path's exact area coverage (D71-CORE, `testing::exact_coverage`) is the
  default and both are one run.

## The exact-blend contract, narrowed (D70, takeover 37); REMAINING SCOPE

**Contract:** every blend luminate performs uses its canonical exact
arithmetic (`shader/blend.wgsl`): composites, groups, tiles, glass panes,
3D contexts, gradients (shader and CPU-raster fallback), on every target
(caches and frames). Stock iced primitives — quads, text, images, meshes,
canvas geometry — retain iced's own (fixed-function) blending.

**REMAINING SCOPE (not done, by decision):** exact blending for iced's own
primitives. It would mean replacing iced's rendering paths for them, not
wrapping their output: drawing each iced layer into a transparent texture
and compositing it exactly cannot undo the rounding iced's blend already
did between primitives inside that layer, and the isolation itself changes
the result (text anti-aliased against transparency, then composited).

What follows from it:
- Flat == 3D is asserted only where both paths get identical input pixels
  and do equivalent operations (`tests/context_rounding.rs`: fully covered
  pixels of the same recorded caches); no universal equality is promised
  for scenes whose iced rasterisation or iced-internal blending differs.
- Order: every luminate primitive draws in `Primitive::render`, each in a
  layer of its own, so luminate's draws keep their call order among
  themselves; against iced's own primitives they follow iced's layer order
  (within one iced layer, primitives before images before text). Tested:
  `tests/exact_blend.rs` `gpu::interleaved_primitives_blend_exactly_in_order_on_every_surface`
  (gradients over and under composites in one layer, a composite over
  iced's text, a gradient over iced's image; each luminate draw held to an
  independent `f64` model over the bytes iced stored under it). Before,
  a gradient drawn after a composite landed under it (128 of 128 pixels).
- No hardware-blend fallback: a presentation surface without `COPY_SRC`,
  or not 8-bit sRGB (`Bgra8Unorm`, `Rgb10a2Unorm`, `Rgba16Float`, ...), gets
  its frame drawn offscreen in `CACHE_FORMAT` (or its own 8-bit sRGB format)
  and converted onto it in one unblended pass. On an 8-bit sRGB surface the
  conversion stores the very bytes; on a unorm or float surface it writes
  the linear value, as iced's own pipelines write into such a surface, and
  the target's conversion stores one of the two nearest values (Vulkan's
  float-to-unorm rule; Intel took the farther one for 11 channels of the
  test scene, llvmpipe for 616). A draw onto a target the exact blend cannot
  take is unreachable by construction; were it ever reached it is refused
  (not drawn), logged once and counted (`testing::blend_counts`).
- D72: an identity composite (whole texels at unit scale, full opacity and
  coverage, a transparent destination, 8-bit sRGB on both sides) stores the
  source's bytes unchanged — including texels iced stored with colour past
  alpha, such as `[241, 31, 80, 223]`. Such a texel is a valid STORAGE of a
  valid colour once the alpha's own rounding is counted (an opaque red at
  alpha 0.8755–0.8765 stores as `(241, 223)`), but not a premultiplied
  colour at its stored alpha (decode(241) = 0.8796 > 223/255 = 0.8745); the
  working-space hold (the blend's and the gradient's `srgb_cap` rule) keeps
  it for every operation that blends or samples, which stores 240 there.
- D85 (takeover 38): ONE validity invariant for every arithmetic store on
  wgpu (blend, resolve, gradient quantiser, filter boundary): the nearest
  colour VALID at the final stored alpha (`iced_animate::premultiplied`).
  The blend's held store used to be the nearest byte of the alpha, one past
  the gradient's cap at 124 of 256 alpha bytes; now both are the cap.
  Open: D100 (the filter boundary's one-to-one carry, D74, loses `A − 1`
  next to white at 30 alphas) and D101 (the mip reduction's sRGB path is
  not under the invariant yet).
- RESOLVED (build round D71-3D): the 3D context no longer multisamples, so
  it needs no per-sample shading (`DownlevelFlags::MULTISAMPLED_SHADING`);
  an adapter without it (some GL ones) is accepted. Its two stages use
  plain render passes over `Rgba32Uint` textures (no storage buffers). Not
  yet run on a GL adapter here.
- RESOLVED on the software backend (finish pass CONTEXT, A1/A2): every
  byte is decided exactly. The corners are the exact conics, a certified
  `f64` tier with depth cells decides almost every pixel, and the exact
  evaluator decides the rest.
- RESOLVED on `wgpu` (finish pass GPUK): exact conic corners and an
  integer enclosure; a byte is stored only when proven. OPEN: a pixel the
  enclosure cannot decide (an exact tie the cut regions' areas do not
  resolve; 0-1 in 4.4k pixels in the test scenes) is stored as its lower
  end and reported as an error, a frame later (the GPU cannot hand its
  samples to the CPU inside a stock iced frame, so the CPU cannot decide
  it); no exact GPU tier yet. See assumptions.md "Finish pass GPUK". If the exact evaluator ever refuses a CPU pixel
  (one of D111's explicit errors), the build round's `f64` value stands in
  and the refusal is logged with `log::error!`. On the software
  backend the context is valued over transparent and rounded, then blended
  by tiny-skia over what is under it: "rounded once" holds over
  transparent only there (wgpu rounds once over the destination).
- RESOLVED (review round CONTEXT, A7): the GPU evaluator took at most 8
  partly covering or crossing planes per plane per pixel and 24 vertices
  per region, leaving the rest out silently. Both backends now integrate a
  pixel by vertical slabs (design §5.1), with no cap on planes or lines.
- AMD: PENDING (`exact_blend`, `context_rounding`, `backend` gpu::).

### D70 cost (takeover 37)

`exact_blend` `gpu::measure_presentation_cost`, 1024×768, wall time per
present including the read-back, three runs (2026-12-01):

| | no gradient | 8 full-frame translucent gradients |
|---|---|---|
| Intel, straight into the target | 3.6–5.3 ms | 30.9–36.3 ms |
| Intel, offscreen frame + conversion | 8.2–8.8 ms | 24.0–26.2 ms |
| llvmpipe, straight | 4.9–6.3 ms | 35.3–37.6 ms |
| llvmpipe, offscreen + conversion | 10.4–11.3 ms | 35.6–42.9 ms |

- Each gradient now costs one copy of its clip rectangle (4 B/px read and
  written: 3.1 MB per full-frame gradient here) and its own pass. On Intel
  the copies alone (the draws left out by a probe) cost under 2 ms for the
  eight; the draws without the copies 35–43 ms: the gradient shader
  dominates, not the copy. (A first run measured 1.2 s for the eight while
  another agent's GPU sweep ran on the same adapter; not reproduced alone.)
- The offscreen frame (only for a surface that is not 8-bit sRGB or lacks
  `COPY_SRC`): one frame-sized texture per window (4 B/px: 3.1 MB here) and
  one conversion pass per frame, ≈ +4.5 ms at this size on Intel and +5 ms
  on llvmpipe in the empty frame (noise dominates with the gradients).
- Memory: the gradient pipeline keeps one destination copy as large as the
  frame (4 B/px) per engine, as the composite and context pipelines do.

### D67 cost

Measured on this tree (`context_rounding` `gpu::measure_blend_cost`,
1024×768, an opaque layer and 8 translucent full-frame layers, wall time per
frame including the screenshot; three runs each, 2026-12-01):

| | fixed function (before) | exact blend (after) |
|---|---|---|
| Intel Arrow Lake, flat | 12.2–14.9 ms | 15.3–22.5 ms (≈ +25–50 %) |
| Intel Arrow Lake, 3D context | 26.5–27.3 ms | 55.8–57.8 ms (≈ 2.1×) |
| llvmpipe, flat | 102–124 ms | 151–182 ms (≈ +45 %) |
| llvmpipe, 3D context | 351–401 ms | 1.44–1.71 s (≈ 4×) |

Per frame of that scene: flat, 9 exact passes and 9 copies (28.3 MB
copied); 3D, 12 passes (clear, 9 pieces, resolve, composite) and 1 copy
(3.1 MB), where fixed function took 2 passes. The 3D cost is the whole 4×
sample target loaded and stored by every piece's pass; scissoring each
pass to its piece, or batching non-overlapping pieces into one pass, are
the obvious next optimisations (not done).

Structure: a flat composite adds one copy of its clip rectangle (4 B/px
read + 4 B/px written) and its own pass (iced ends and restarts its pass
around a layer's `render()` primitives); a context of N pieces takes N + 3
passes (clear, one per piece, resolve, composite) and one copy, where it
took 2, and each piece pass loads and stores a whole 4× sample target.
Memory: a second 4× sample target per context (16 B/px of its area), and
one destination copy as large as the frame per engine and pipeline
(composite, context: 4 B/px each).

## History: the fixed-function blend before D67 (D61 measurements)

Measurements:
- gamma-correct build, Intel Arrow Lake (2026-12-01, takeover 33,
  `r33-d62-intel-linear.log`): 512 of 512 px differ, by up to about 45
  steps (linear vs encoded blending); the GPU context and the GPU flat path
  decide exact half steps alike (48 down, 256 up, 1 232 neither).
- Before D60 (`web-colors` builds, encoded blending), fixed-function
  rounding as measured: AMD (RADV, takeover 32) nearest except at exact
  ties (blend ties 1 472 down, 64 up; resolve ties 142 down, 2 up; 99 px);
  llvmpipe (takeover 32) not nearest (68 of 384 single-blend channels one
  step low; 366 px); Intel Arrow Lake (takeover 33,
  `r33-d61-intel-before.log`) not nearest either (348 of 768 full-row
  channels match no rounding of the model) and every exact half step down
  (1 536 of 1 536, context and flat alike): 379 px.
Within-backend equality is unaffected.

## Fixed (D64, takeover 36): wgpu filters and the sRGB caches' storage

The filter executor works on encoded-premultiplied values while wgpu's
caches hold `encode(c_lin·a)`; translucent filter inputs and outputs were
misread (red glass over white showed `[220, 170, 170]`). Every wgpu filter
path now converts at its load and store through one table
(`effect/boundary.rs`; definitions in `docs/design/filter.md`, "Filter
boundary"). Limit, by design: the first load of a translucent wgpu texel
keeps only what an encoded-premultiplied byte holds (at alpha 1/255, 2
colours of the cache byte's 14), so a filter over very faint translucent
content can move those colours by a few levels near black; later cycles hold
still. Validated on Intel and llvmpipe; AMD PENDING (to run on nuc).

## Fixed (takeover 36, D65): the wgpu fast path is gone

wgpu read a texture that was all of its layer through the hardware's
bilinear filtering, under a 2/255 contract that sRGB textures broke (4
levels on Intel near black). Every read now goes through the one exact
sampler (`composite.wgsl` `reconstruct_at`), glass over a whole derivative
included; `tests/sampling.rs` checks it against an independent `f64` model
and one texture against tiles, byte for byte, on Intel and llvmpipe. AMD:
PENDING (not run; no AMD adapter on this machine): to run on nuc
`sampling` (all, `measure_read_cost` for the cost), `glass_reach`,
`partition_lattice`, `snapshot_tiles`, `seams`, `glass_tiles`,
`glass_cache`, `snap_reads`, `review`, `cross_scene`.

## D76 (takeover 38 PERF): the read's cost traced and cut, results unchanged

GPU timestamps (D46, `testing::gpu_timestamps`) now time the crate's own
passes, and controlled shader variants built from the production WGSL
(`texture_cache/src/perf_tests.rs`, test code only) time the read, the
decode and the blend apart. Microbenchmark, 1024×768, one full-target pass,
unit-scale fractional translation (every tap read), median GPU ms of 3–5
rounds of 12 passes, other agents loading the machine:

| pass | Intel Arrow Lake | llvmpipe |
|---|---|---|
| floor (a hash written) | 0.15 | 7–12 |
| 16 raw texel loads | 0.24 | 18–22 |
| 16 exact decodes (search), no memory | 4.9 | 95–116 |
| exact blend alone | 0.45 | 18–20 |
| Catmull-Rom read, no decode (not exact) | 0.30 | 26 |
| Catmull-Rom read, exact (search decode) | 5.2 | 93–165 |
| Catmull-Rom read, exact (byte table, D76) | 0.82 | 41 |
| Bilinear read, exact (search decode) | 1.7 | 45–52 |

The decode (`blend_exact_decode`: an 8-step search per colour channel per
tap) was ~90 % of the read on both adapters; neither the sampler's
arithmetic nor the blend is the bottleneck. D76's fix reads the source's
bytes (see CHANGELOG). Rejected candidates, measured: an exact encode
started from a `pow` estimate and corrected to its bucket (exhaustively
equal to the search over all 2^32 inputs on Intel and llvmpipe) halves the
decode on Intel but is SLOWER on llvmpipe (1.2–1.5×); a three-`sqrt`
estimate is equal on llvmpipe's Catmull-Rom and 2× on its Bilinear. Both
stay in `perf_tests.rs` as measured alternatives, not shipped. AMD:
PENDING (`perf_tests`, `tests/perf.rs`, `tests/read_bytes.rs`).

## Open (D65 cost): the exact sampler costs more than the hardware's filtering

Wall clock (no GPU timestamps on this path, D46), `sampling`
`measure_read_cost`, on one tree with the old hardware path put back by a
probe for the comparison; medians, noisy (other agents shared the machine):
- 8 composites of a 1 024² texture at a fractional place: Intel Bilinear
  ~28–67 ms hardware vs ~37–58 ms exact, Catmull-Rom ~27–48 vs ~51–71;
  llvmpipe Bilinear ~134–190 vs ~412–434, Catmull-Rom ~300 vs ~1 000–2 300.
- One 1 024 × 768 frame (a full-window layer moved by a fraction, screenshot
  included): Intel Bilinear ~4–12 ms vs ~8–12, Catmull-Rom ~5–8 vs ~10;
  llvmpipe Bilinear ~15–24 vs ~52–77, Catmull-Rom ~17–20 vs ~112–206.
Every texel load now also goes through D67's exact decode (`blend.wgsl`),
which the hardware path did not; the two costs were not separated.
Optimisation done: each kernel column and row found once, the kernel
unrolled (byte-identical to before: 72 frame digests equal on Intel and
llvmpipe); its gain is within the noise of these measurements. AMD:
PENDING.

## Fixed acceptance (D62): per-backend references and strict partition equivalence

Under D62 each backend is checked against an independent reference in its
own space (`texture_cache/tests/space`). Converted in takeover 36, each now
exact per pixel against an independent reference and green on CPU, Intel
and llvmpipe (AMD PENDING): `transform`, `transform3d` (the resample model,
`space/resample.rs`), `backend` stretched masks, `named_group` (its interval
model carried in the backend's space). Converted in takeover 37, the same
way: `backend` glass over a turned source (was
`the_backends_agree_on_glass_over_a_turned_source`, CPU vs GPU within 8, RED
73; now `glass_over_a_turned_source_matches_the_reference` per backend,
against `space/glass.rs`: the exact blur stored in 8 bits, D64's carry on
wgpu, the read through the turn), and `lod`'s far group's presence check
(an encoded-byte threshold; now the member's colour as each backend stores
it). `filters` and
`frosted_compat` are converted (takeover 36, after D64): each backend
against the software backend's stored texels carried into its own storage
and composited in its own space. Since takeover 37 nothing is left out
there: `filters`' "minified shadow" scene is checked stage by stage (its
filtered texels from an unminified twin, the reduced level read back
against an `f64` 2×2 halving in the backend's space, `tests/space/reduce.rs`,
the picture against the resample model), and a rounded pane's arc pixels
against the pane's exact coverage (`rounded_coverage`) with each backend's
stores at that coverage, the texel pinned by the square scene that reads the
same derivative. Found in takeover
36 (first GPU run of `filter_tiles` since D60), the remaining four
cross-backend assertions in `filter_tiles` have now been re-specified. The
original complex authored scenes remain and require strict whole/tiled
equality within each backend; separate analytic probes derive each backend's
stored and composited values independently. Every original rounded/minified
case and both analytic probes are exact on software. After the shared final
Reader map correction, all eight original complex GPU scenes are also exact
whole/tiled matches on Intel and llvmpipe; no cross-backend tolerance replaces
either backend's own reference.
Converted in takeover 38 (exact per backend, no tolerance; new model
pieces `space/clip.rs`, the product-rule clip coverage, and `space`'s
`composite`/`into_transparent` stores; green on CPU, Intel and llvmpipe,
AMD PENDING): `clips` (every pixel of every case, and the masked overlap
scene on both backends; masks vs planes within wgpu kept at 1),
`corner_coverage` (wgpu held to D73 (a)'s stored pair; the CPU parity
dropped), `extremes`' far member, `layers`' faded parent and translucent
planes (exact stores), and `layers`' turned clip (now
`the_clip_covers_as_its_rule_says`, every pixel against the product rule),
`backdrop_3d`'s per-backend half (exact). `backdrop_3d`'s cross-backend
outline bound is printed only (D106: until D71's exact coverage gives
outlines a reference). Still comparing the backends and RED:
`overflow_cut`'s old `gpu::backends_clamp_catmull_rom_alike` (D107) is
replaced (review round, GATE) by the per-backend check D107 chose:
`known_issue_d107::composites_match_the_model_over_their_texels` (and
`…_on_a_gpu`) log every composite drawn onto the frame
(`testing::log_composites`), read back the texels each one read
(`testing::texture_bytes`: a layer's tiles and levels) and hold every
pixel to an independent model over them. With D93's composition runs off
every case matches on tiny-skia and Intel (the composite contract holds
stage by stage). RED (not ignored) with runs on, the default since the
finish pass: 19–67 pixels per case, all on a layer's or group's outer
last row or column, a few levels apart — a run values an edge by its
area, the model by the composite's one-pixel centre ramp; the model is to
follow the runs' contract (owner of runs). Owned by
others: `raster_bounds` `gpu::begun_rasters_draw_as_on_the_gpu` (its
gradient case CPU 128 vs GPU 188; gradient tests). And one of D70's: `sharpness_ab` (iced's text drawn in place vs the
same text cached then composited exactly: 131 pixels 1 level apart, 0 with
composites forced to fixed function; question D90, re-specified in
takeover 38: the difference is now printed, not asserted).

## Fixed (build round, D104): `Cached` at scale 1.25; traced (D105): no frame on a new scale's first capture

- D104: `Cached`'s bleed was 2 LOGICAL pixels; at 1.25 that is 2.5 device
  pixels, so a resting `LayoutOnly` texture lay half a device pixel off
  the grid and was resampled (blurred: 5 100 channels from the in-place
  draw, worst 205, Intel). The content now lands `ceil(2 · scale)` whole
  texels in (`geometry::bleed_inset`, `CompositeGeometry::inset`), for the
  record, the composite and the tiles alike. New
  `sharpness_ab` `a_resting_cached_widget_is_a_whole_texel_copy_at_every_scale`
  (the real widget, scales 1 to 2.25): every pixel the canonical blend of
  the texel under it. RED with the old bleed at 1.25, 1.75 and 2.25 on
  Intel and llvmpipe (1 808 to 3 591 pixels); GREEN now, with `…_at_1_25`.
- D105, traced: not text. A renderer reset (not begun with
  `begin_frame`) draws at the scale it last ended a frame at; captured at
  another scale, the frame is not captured (`FrameError::ScaleMismatch`):
  `Headless::screenshot` answers with NO bytes, which read as "every pixel
  white". By design (a window keeps its previous frame and redraws at
  once, `compositor::skip_mismatch`). `sharpness_ab` now begins each frame
  for its target; `a_frame_drawn_at_another_scale_is_not_captured` pins the
  behaviour.
- AMD: PENDING (`sharpness_ab`).

## Fixed (takeover 37, D75): glass over a tiled filtered layer, rounded apart from one texture

`filter_tiles` `glass_over_a_rounded_filtered_layer_matches_one_texture`
(software) and `gpu_…` (wgpu) allowed 1 step between tiles and one texture
and were 1 (software, 300 bytes) and 2 (Intel, llvmpipe) apart. Traced with
controls: square corners (the missing store of the filtered picture alone)
160 / 137 bytes; invert alone, an exact filter (the cut alone) 39 / 36
bytes, around the arcs; no filter 0. Two causes: the tiled cells stored
the corner cut on its own (a rounding one texture never makes) and ran the
layer's filter and the pane's blur as one composed chain (no store of the
filtered picture where one texture makes one). Now each cell runs the
layer's own job (cut and filter together, in the one texture's lattice,
the mask moved by whole texels only) and stores it; the pane's frost reads
that store. Strict now (0 bytes) on software, Intel and llvmpipe (AMD
PENDING: to run on nuc, `filter_tiles`, `filters`, `frosted_compat`,
`filter_boundary` gpu::), for the rounded scene, both controls, a fractional pane,
translucent filters and a repeated chain with blurs, shadows and opacity;
on wgpu also with the layer at fractional places. Cost (`r37f-cost.log`; one frame of the
2 460 × 180 scene with the glass cells re-recorded every frame, median of
31, two rounds each, a shared machine): software 61/62 ms new vs 104/77
old (rounded scene), 1 378/1 076 vs 1 224/1 423 (repeated chain); Intel
20/19 vs 25/18, 34/35 vs 33/32; llvmpipe 214/165 vs 187/173, 530/366 vs
477/541. No difference beyond the run-to-run noise: the store replaces
the old cut job's store, and the layer's filter runs once per cell either
way. The cross-backend half
of the old test is its own test now,
`gpu_glass_over_a_rounded_filtered_layer_matches_the_software_backend`, RED
(73), the D62 contract class of its neighbours above.

## Fixed (takeover 38, D87): a tiled layer at a fractional place

On the software backend a cached layer at a fractional layout place
(30.4, 29.65) drew differently in tiles than in one texture, with no filter
and no glass (up to 141 steps along its edge rows). Cause: at rest
`PixelSnap::LayoutOnly` (the default) snaps the composited origin and one
texture records the content `BLEED` texels in, so the image moves with the
snap unresampled; the tiles of the same snapped grid recorded the content
at its unsnapped layout place, a fraction of a texel off. Tiles now record
it where one texture does (`Cached::record_tiles_counted`, the layout
origin less the composited one; damage regions moved the same way). Why
wgpu showed 0 before is not traced (`Shape` snapping its own quad on wgpu
would explain it; not verified). Test: `filter_tiles`
`a_tiled_layer_at_a_fractional_place_matches_one_texture_and_the_model`
(tiles, one texture and an independent `f64` model of the snapped place,
byte for byte; `PixelSnap::Never` tiles against one texture), and the
fractional-layer cases now in the software D75 test.

## Fixed (takeover 38, D88): a minified filtered layer re-filtered every frame

A filtered layer drawn minified composited only its reduced level, so
nothing used its full-resolution filtered texture; the store freed it at
the frame boundary and the next frame ran the filter again (every frame on
the software backend, measured) although nothing changed. Now:
- drawn minified from a reduced level kept for the same stamp (source,
  filter parameters, region, scale), the filter does not run and the
  full-resolution texture is let go: only the reduced level is kept;
- glass over it (`note_flattened`) keeps the full-resolution texture while
  it reads it (not evictable while its reads are recent) and, on its first
  frame, makes it again if it was let go (`refilter_for_glass`, one run);
  once glass is gone the texture is freed again;
- magnifying, or another level, makes it again if it was let go (one run
  at the change; then none).
Test: `filters` `a_minified_filtered_layer_keeps_only_its_reduced_level`
(filter runs per frame, textures held, and every frame against a fresh
window). A pane's minified BACKDROP (`draw_backdrop` through the same
reduction) re-filtered every frame at rest (D103, measured: one backdrop
filter run per frame, `tests/backdrop_minified.rs`, CPU); fixed in the
build round as D88: drawn from a reduced level kept for the backdrop's
stamp, `prepare_backdrop` no longer makes the full-resolution backdrop
again because the store let it go (runs `[1, 0, 0, …]`, CPU and Intel).
Only for a pane that is not grouped and has no members (its only reader
is `draw_backdrop`); a grouped pane's surface still reads the full
resolution (not measured; assumption, build round GLASS).
A transform change ran the filter once (the stamp held the picture's
version, which the composite's transform changes): D102, fixed in the
build round (the stamp is what the filter's output depends on; a moving
filtered layer ran its filter every frame; `filters`
`a_transform_change_does_not_run_the_filter_again`).

## Fixed (takeover 36, D68): GPU gradients quantised in linear units; open (D73): wgpu's linear alpha

Fixed: the `wgpu` gradient (shader and CPU raster) rounded colour to
`1/255` of linear light and the sRGB target encoded it, up to 13 stored
levels a step near black (7 high undithered, 18 dithered, Intel). It now
dithers and rounds the encoded level once (`docs/design/gradient.md`,
"Dithering and quantisation"); `tests/gradient_storage.rs`: every level
stores itself, near-black and translucent ramps within rounding of
`gradient_reference`. `gradients.rs`' 16 GPU tests hold the shader to the
CPU raster in wgpu's storage.

D73 (takeover 37): `gradient_evidence` now holds each backend's STORED
levels to the `f64` reference as stored (`gradient_reference::storage`,
analytic corner coverage in `gradient_reference::exact`), and checks the
displayed bytes are exactly that store composited. The alpha storage and
the corner slivers are no longer counted as the implementation's error
(they are reported apart: up to 6.3 displayed steps in its cases on wgpu).
Fixed (D89, takeover 38 and build round GRADIENT): hard edges are now
integrated over the area each side covers (the conic sweep, the radial
disk, corner sub-pixels refined until the byte is decided); a seam pixel's
piece unwrapped below 0° took the start pad's colour (7 levels, found by
`gradient_evidence`; `jump.rs` `seam_pixels_take_each_side_of_the_seam`).
`gradient_evidence` meets every target on the software backend and on
Intel (shader and CPU raster); snapshots (`gradient_reference::snapshot`)
and gradient boxes 1e9 and 1e12 px away are held to the reference as
stored (≤ 1 level). Inputs past 2^40 device pixels (1e30): by design
since the review round, a declared contract rather than exactness — the
phase of a repeating gradient that far out is not specified; every pixel
is a colour of the gradient and a draw is repeatable
(`docs/design/gradient.md`, "Far inputs: the contract"; tested at 1e20,
1e30 and 1e38 on both backends). On `wgpu`
the shader runs only the fast path; every exact pixel is the CPU's
(`docs/design/gradient.md`, "The CPU's share"). AMD: PENDING (to run on
nuc: `gradient_storage`, `gradients`, `gradient_evidence`,
`gradient_variants`, `gradient_background`).

## Fixed (takeover 35, D66): a primitive's last column at a fractional scale (wgpu)

iced sets a primitive's viewport to its bounds times the scale without
rounding (its scissor is rounded). The crate placed composites and glass on
whole device pixels and mapped them back to logical units; at 1.25 the
round trip came back ulps short (131.99998 for a 132-px tile) and Intel
dropped that column: `snapshot_tiles` and `partition_lattice` red on Intel.
The bounds then overhung by a quarter device pixel.

Superseded (takeover 37, D69): that overhang could make the viewport
`limit + ½` for a primitive as wide or tall as the device's texture limit,
which wgpu refuses (and with no overhang the round trip can still land
ulps past the limit). Since D70 no luminate primitive draws under iced's
viewport (every one draws in `render`, its own pass), so the overhang is
removed; an axis at the limit is handed a quarter pixel inside it
(`renderer::tests::a_primitive_viewport_is_valid_and_its_scissor_exact`:
at, one past and far past the limit, fractional origins at 1.25; red with
the overhang (1200 cases) and with neither overhang nor guard (103)).
`blend::tests::no_primitive_draws_in_iceds_pass` fails if a primitive
defines `draw` again. `snapshot_tiles` and `partition_lattice` (D66's
reproducers) re-run on Intel and llvmpipe.

## Fixed (takeover 34, D63): iced's `web-colors` is refused at compile time

Colour is gamma-correct only (D60), and iced's default `web-colors` must be
off in the application's `iced` line. `iced_texture_cache` now fails to
compile when it is on (a const assert on
`iced_graphics::color::GAMMA_CORRECTION`, which is false exactly when
`web-colors` reaches `iced_graphics`), naming the fix. Proved by building
with `--features iced/web-colors`: compiles without the assert, refused
with it. There is no automated compile-fail test (it would need a
trybuild-style dev-dependency). A build without the wgpu backend never
sets the flag (`iced_renderer`'s `web-colors` reaches only `iced_wgpu`),
and nothing differs there.

## By design (decision 4): a gradient's first frames are the CPU's raster, then a one-time step

A window's `wgpu` renderer builds a gradient variant's pipeline in the
background (Mesa ANV, its cache off, since the build round: 0.66-0.99 s for
every variant measured, linear, radial or conic, llvmpipe 0.16-0.76 s;
round 36: 2.4-2.7 s for a
linear gradient, 8.4 s for a radial, 11-14 s for a conic; it was 66 s and
3 GB for every gradient, on the UI thread). Meanwhile the gradient is drawn from the CPU's raster, and when
the pipeline is ready every window draws again (`wake_on_pipelines`,
started by `iced_luminate`'s entry points; an application started
otherwise batches it with its boot task or adds `pipeline_wakes` to its
subscription — without either, the raster stays until the window draws
again for another reason). The CPU's raster and the shader agree to the
byte on most draws but not all, so the gradient changes once when the
pipeline replaces the raster: re-measured after D68 (takeover 36), on
Intel ANV 132 of 204 draws identical and on llvmpipe 140 of 204, every
difference at most 1 level, dithered or not (before D68: up to 4 levels
undithered, one outlier of 13, and 13 dithered) (`tests/gradient_variants.rs`,
`measure_the_cpu_raster_against_the_shader`). Accepted (decision 4, Q3).
Open (build round): on llvmpipe the overview's Gradients page's first
frames (the CPU's rasters while the pipelines build, and the paints' CPU
shares) reach 428 ms; its steady frames 37 ms (max 75). Intel: 92 ms, then
0.4 ms. Review round (weston, mailbox, load ~20, one run each): first 10
frames max 235 ms before and 199 ms after the CPU raster's blit read its
sRGB table from a uniform (a WGSL `const` array before); the paints'
shares cost 3–73 ms each when their pipelines land (5 656 pixels in
57 ms). Finish pass (load ~12, two runs): first 10 frames max 142 and
147 ms, steady median 32 ms (max 58–59); Intel steady 3.7 ms (max 5.7),
first 130 ms. The frames pipelines land in now compute no share on the
drawing thread (a paint whose raster is at hand keeps it while its share
is computed on a thread of its own: 0 ms there against 48–63 ms before,
A/B on one binary), rasters are computed off the drawing thread, and an
exact radial pixel is ~1.5× cheaper (same bits). What remains is the
page's first frame: every gradient's raster, whose exact pixels (about
5 600 for each of the page's two radial samples, 18–27 µs each on one
core) are inherent to computing them exactly on the CPU, beside about
60 ms of the frame that is not the gradients'. Still over 100 ms: open.
AMD: PENDING.
Each variant is still built once per `iced_wgpu` renderer (a window's and
each pooled renderer's: a cached layer's records build their own), one
build at a time in the process, and Mesa keeps the memory it compiled
with: the overview's gradients page (Intel ANV, Mesa's cache off) draws
at 2 s from the CPU's raster, its six builds end by 33 s, and the process
peaks at 1.6 GB and stays there.

## Seen in the full GPU sweep of 2026-11-29: pre-existing, AMD and llvmpipe

Takeover 18 ran every test binary of `iced_texture_cache`, `iced_animate`'s
`path_widget` and `iced_luminate` under `ICED_TEST_BACKEND=wgpu` with
ignored tests included, on AMD (RADV) and llvmpipe. Besides D33 (fixed
in takeover 19), these fail. Each fails at the item 3 commit (2504116, in a scratch worktree)
with the same message, and the same with D30's fix switched off:
- `layers` `gpu::review_a_context_plane_matches_a_flat_one` (above): on AMD
  too, case 1, 12 steps at (11, 12), as on NVIDIA.
- `far_content` `known_issue_corner_on_two_tile_partitions_on_wgpu` (above):
  on AMD, 88 and 40 pixels (the table's 89 and 42 were measured on another
  adapter). On llvmpipe it passes.
- `far_content` `gpu::far_content_never_changes_the_view`, llvmpipe only:
  case 27 (reach `4.06·10³¹` each way, solid end, lead 9, scale 0.5), 80
  pixels, the first at (9, 10), 255 vs 238. Not investigated.
- `tiles` `gpu::a_huge_canvas_draws_as_a_small_one` (AMD and llvmpipe) and
  `gpu::a_huge_editor_draws_as_a_small_one` (AMD): "Turned: differs by 1".
  Build round (FIXUP): Turned and Context now equal on Intel and llvmpipe
  (since D65's one exact sampler, not traced further). The run then
  reached the Faded placement, which failed "nothing drawn" on wgpu: the
  test's own check expected half-opacity red over white at encoded
  (255, 128, 128); blended in linear light (D62) it is (255, 188, 188).
  The check now accepts both spaces; `tiles` is green on Intel and
  llvmpipe. AMD: PENDING.
- `glass_cache` `gpu::a_minified_layer_reads_alike_at_every_level`
  (llvmpipe), as above. (`overflow_cut`'s level-4 known issue: fixed in the
  review round, above.)

## Resolved (D17): a gradient's period decision through WGSL's `/` (AMD RADV)

On the AMD Radeon RX Vega M (RADV), `/` lands up to 2 ulp off, and
`shader_algebra`'s `x − L·⌊x/L⌋` (x = 10⁹ + 64, L = 360) took the period
before (320 where the CPU gives 0). Every period and turn decision in
`gradient.wgsl` now takes the exactly rounded `divide` (`divide.wgsl`,
shared with the filter shader); see `docs/design/gradient.md`. How RADV
lowers `/` is still not identified. No rendered case was found that the
old `/` gets wrong (`gradients.rs` `far_periods_draw_as_on_the_cpu`
passed with it too); `shader_algebra` is the evidence.

## Resolved (D36, D37): the embedded scrollbar gutter depended on history

**Status:** resolved. A vertical or horizontal `Scrollable` with an
embedded scrollbar (`Scrollbar::with_spacing` or `Scrollable::spacing`)
kept iced 0.14's rule of trying the previous layout's gutter first. When
the gutter re-wraps the content so it overflows only with it, the settled
layout depended on how the scrollable got there (a fresh one kept the
gutter, one resized from wider did not); when it overflows only without
it, the layout alternated. Now each layout decides from its own content
and limits (`Gutter::Auto`: no gutter if the content fits without it,
else the gutter), and `Gutter::Always` reserves it unconditionally. Tests:
`texture_cache/src/widgets/scrollable/gutter_tests.rs`.

## Deferred: review work not done before the round-8 commit

**Status:** open. Each item below was decided or raised in review and has
not been done. The work was committed with them outstanding to keep a
development check under an hour. Nothing here is verified as harmless.

- **`opaque()` guards in `gradient.wgsl`, targeted tests.** Decided (option
  (a)), not done. Write tests aimed at the decisions that depend on
  rounding: period and turn seams at `t ≈ 10⁸` on radial and conic; piece
  resolution; the interval ends. Run forced-fold ablations for every guard
  on all three adapters: `shifted`, the repeat and turn interval ends, the
  trapezoid ends, `local` and the edge vectors. Explain with evidence why
  round 7's 196-level failure no longer reproduces. Then keep only the
  guards a test shows are needed, each naming its test in a comment.
  Until then, the current guards stay as they are; it is not shown which
  of them are needed.
- **`tests/extremes.rs`, the colour model of the "as small as it may be"
  view.** Its expected pixels come from a least-squares fit of a
  linear-light blend, which could absorb a real error. To do: compare
  instead with an independent `f64` reference of the same view. Box-filter
  the full-resolution content in linear light, premultiplied, at the
  level-8 footprint, under a stated tolerance. Show that the comparison
  fails for a wrong prefilter, such as averaging in sRGB or stopping at
  level 5.
- **`visible_tiles` and corners at or behind the eye's plane.** Raised
  in review, not yet shown by a test. A visible corner with no finite
  stretch is reported dropped, where `mip` treats it as needing full
  resolution. To do: make it take the finest level, as `mip` does; explain
  each tile count this changes; add a fail-first perspective test whose
  corner crosses the eye's plane.
- **`shader/context.wgsl` (and the CPU `context.rs`), the premultiplied
  clamp.** Not checked. Round 8 added a premultiplied clamp to the
  Catmull-Rom sample in `composite.wgsl` and `resample.rs`. Whether the 3D
  context's shader has the same gap is unknown. If it has, it needs a fix
  with a fail-first test on both backends.
- **GPU permits, overlap validation.** Not done on the final tree. The
  cross-process pool (`gpu_permit.rs`, VRAM-weighted) is enabled for GPU
  test runs with `LUMINATE_GPU_PERMITS=on`.
  Still to do: a fresh snapshot, at least three runs of the ignored suite
  and sweep overlapped and one run sequential, with timings; and a recheck
  of the 7 mismatches seen overlapped, which also failed alone on an older
  snapshot. Until then, run GPU test binaries one at a time.
- **This exact tree was not re-run on the GPU.** `./ci.sh` passed on the
  committed tree. The ignored-only GPU suite, the 1–128 differential
  sweep and `adapters.sh` (gradient, evidence, clip, corner and
  shader-algebra GPU tests on NVIDIA, Intel and llvmpipe) were not run on
  it; round 8's agents ran the GPU tests of their own changes, not the
  whole set together. The tiling and context GPU binaries were not re-run
  either. The last changes before the commit were feature gates for
  single-backend builds.
- **Long tests, deferred by policy until all major stages are done:**
  `DIFFERENTIAL_LONG`, `GRADIENT_RESIZE_LONG`, the full extreme runs and
  the 5 000-case filter property run (with the evidence table measured
  again).
