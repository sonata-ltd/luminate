# Known issues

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

## Open: a minified group's corner on two tile partitions (wgpu only)

**Status:** open, not investigated. Tracked by
`texture_cache/tests/far_content.rs`,
`one_texture_or_tiles::known_issue_corner_on_two_tile_partitions_on_wgpu`
(ignored with this reason); the rest of the property
(`one_texture_or_tiles::never_changes_the_view_on_wgpu`) runs and passes.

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

## Open: past level 4, a layer's tiles and its one texture minify apart

**Status:** open, by construction; not changed in round 8. Tracked by
`texture_cache/tests/overflow_cut.rs`,
`known_issue_supersampled_levels::a_layer_minifies_alike_past_level_four`
(ignored with this reason). Up to level 4 the same comparison runs and
passes on both backends (`a_layer_minifies_alike_in_one_texture_or_tiles`).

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
  cross-process pool (`gpu_permit.rs`, VRAM-weighted) is on by default.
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
