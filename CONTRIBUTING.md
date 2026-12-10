# Contributing

## Before every commit

Run `./ci.sh`. It enters `nix develop` and runs, in tiers:

| Command | Runs |
|---|---|
| `./ci.sh fast` | formatting, Clippy with warnings denied (every target, and each library alone per backend, as users build it), the CPU tests and the doctests: the pull-request gate |
| `./ci.sh gpu` | the GPU tests (see [GPU tests](#gpu-tests)), the nightly ones excluded |
| `./ci.sh nightly` | the long sweeps and measurements (tests in a `nightly` module) in release, on the CPU and then on lavapipe, and `cargo bench -p iced_luminate --bench widget_cost` |
| `./ci.sh` (or `./ci.sh full`) | `fast`, plus the feature checks, rustdoc, the publish dry run and `cargo deny` |

Run at least `./ci.sh fast` before every commit, and `./ci.sh` plus
`./ci.sh gpu` before a pull request that touches rendering. CI also checks
other operating systems, the `rust-version` toolchain (`msrv`), the GPU
tests on lavapipe and Mesa GL, and `cargo-semver-checks` on tags. Never
force-push shared branches.

`ci.sh` runs the tests with `cargo nextest run` (cargo-nextest is required;
the dev shell has it; settings in `.config/nextest.toml`), which runs every
test in its own process with a time limit per test. nextest does not run
doctests, so each nextest step is followed by `cargo test --doc` with the
same packages and features. A test must therefore not rely on another test
having run in the same process; plain `cargo test` still runs the same
tests.

Each crate has one integration test binary, `tests/it`, organised by
feature: run one area with, for example,
`cargo nextest run -p iced_texture_cache --test it -E 'test(/^tiling::/)'`.
Shared helpers (the tolerance constants, pixel comparisons, renderer
builders, generators) live in the unpublished `luminate_testkit` crate
(`testkit/`). A test that runs longer than about 30 s belongs in a
`nightly` module.

`ci.sh` builds and logs under `CARGO_TARGET_DIR` (else `target`), so runs
with different target directories can go side by side. Its package lane
(`cargo publish --dry-run`) needs the network and uses a cargo home of its
own under the target directory, seeded from yours, which it only reads.
`CI_LANES="package fmt"` runs only the named lanes (not a full ci).

The package lane compile-checks the unit tests in all four archives (and the
integration tests in `iced_page_router`; `iced_animate`, `iced_texture_cache`,
and `iced_luminate` exclude `tests/**` from their published tarballs) with
default and all features, and runs the `iced_animate` doctests in both
configurations.
Tests that use the private `filter_reference` and `gradient_reference` crates
live in the unpublished `workspace_tests` crate alongside the workspace examples.
Cargo removes path-only dev-dependencies when it generates a release manifest.

## Commits

Keep each commit to one logical change. Use a conventional commit subject
with the crate as its scope, such as `feat(animate): ...` or
`fix(texture_cache): ...`. Explain what changed and why in the body.

## Versioning

All four crates are released together with the same version
(`version.workspace = true`). `iced_texture_cache` re-exports `iced_animate`,
and `iced_luminate` re-exports all three, so their versions must match.
Internal dependencies are declared with a version and a path in
`[workspace.dependencies]`, and the lockstep release keeps them in sync.
`iced_animate` and `iced_texture_cache` are pinned exactly (`=0.2.0`): the
crates above them use their `#[doc(hidden)]` internals, which carry no semver
promise.
The six support and test crates (`luminate_examples_support`,
`luminate_consumer_check`, `gradient_reference`, `filter_reference`,
`workspace_tests`, `luminate_testkit`; see `RELEASING.md`) are `publish = false`
and never published. Before 1.0, breaking changes are
acceptable and are listed in `CHANGELOG.md` under **Changed**/**Removed**.
See `RELEASING.md` for the publish order. `rust-version` in the workspace
`Cargo.toml` is the toolchain the dev shell builds and tests with; raise it
with the toolchain, never above it.

## Code

- New behaviour comes with a test; a bug fix comes with the test that would
  have caught it. Unit tests live inline in the module; black-box tests in
  `tests/`.
- Pixel assertions follow one tolerance policy, stated at each assert with
  its reason: exact for CPU arithmetic and for the same pipeline drawing the
  same thing two ways (retained against fresh, tiles against one texture);
  at most 2 levels (8-bit) per channel for GPU output against an `f64`
  reference; across backends (wgpu against tiny-skia) at most 8 levels on
  anti-aliased edges and filtered pixels, exact where the backends already
  agree exactly, and at most 1 px of geometric drift. Use the named
  constants of `luminate_testkit::tolerance` (`docs/design/tolerances.md`);
  a contract none of them fits gets a named local tolerance with its reason.
- Every public item and every module is documented (`missing_docs` is
  denied). Crate roots include their README; every README snippet is a
  doctest, marked `no_run` only when it opens a window.
- Library code uses `iced_core`/`iced_runtime`/`iced_graphics`; only
  `iced_luminate` and the examples use the `iced` facade. Everything builds on
  Linux, macOS and Windows; `x11`/`wayland` are pass-throughs only.
- Names for a value that is both read and configured: `width()` reads it,
  `with_width(v)` is a consuming builder, `set_width(v)` mutates through
  `&mut self` where that is needed. No `current_width()`, `width_value()` or
  similar workarounds. `with_*` also names constructors (`with_children`).
  Where no getter takes the plain name, builder setters stay unprefixed, as
  iced's are (`.padding(..)`, `.width(..)`). No `is_*` setters.
  Constructors, builders and pure getters are `#[must_use]`.
- Widgets for applications live in `iced_luminate::widget`: iced's containers
  are re-exported by name with Luminate's default `Theme` and `Renderer`
  (never by a wildcard), and `Stack` is `iced_texture_cache::Stack`.
- Prose is British ("colour"), identifiers follow iced ("Color").

## GPU tests

GPU tests are `#[ignore]`d (they need an adapter). Run them with:

```sh
./ci.sh gpu                            # lavapipe (Mesa's software Vulkan)
CI_GPU="lavapipe intel gl" ./ci.sh gpu # several backends, one after another
```

`CI_GPU` names the backends: `lavapipe` and `intel` select a Vulkan ICD
file from `VK_ICD_DIR` (default `/run/opengl-driver/share/vulkan/icd.d`),
`gl` runs wgpu's GL backend with libEGL/libGL from `LUMINATE_GL_LIBS`
(default `/run/opengl-driver/lib`). Each backend runs

```sh
LUMINATE_GPU_PERMITS=on ICED_TEST_BACKEND=wgpu WGPU_BACKEND=vulkan \
  cargo nextest run --profile gpu --workspace --all-features \
  --run-ignored only -E 'not test(/(^|::)nightly::/)'
```

(`WGPU_BACKEND=gl` for GL), followed by the `iced_test::Simulator` tests in
`iced_luminate`, `iced_page_router`, and `iced_animate` under
`ICED_TEST_BACKEND=wgpu` (without `--run-ignored only`, excluding `nightly`),
and then the `iced_wgpu/web-colors` GPU suites (`gradients::storage::`,
`sampling::cache_format::`, `gradients::first_frame::`, `shadows::gpu::`,
`compositing::gpu::`, `composition::gpu::`, and `decorations::gpu::`).

Each participating headless `wgpu` renderer reserves one device slot and
its estimated video memory. The `on` setting allows 48 devices sharing
3 072 MiB. Set `LUMINATE_GPU_PERMITS` (positive slot count, `on`, or `off`)
and `LUMINATE_GPU_VRAM_MIB` (MiB limit, or `off`) to tune concurrency;
optional `LUMINATE_GPU_DEVICE_MIB`, `LUMINATE_GPU_PERMIT_DIR`,
`LUMINATE_GPU_PERMIT_TIMEOUT`, and `LUMINATE_GPU_PERMIT_LOG` control the
per-device estimate, lock directory, timeout, and trace log. A test builds
its renderer with `luminate_testkit::gpu`: `wgpu_for(GPU_MIB, default)`
takes the video memory from the file's table of tests that draw large
textures (`iced_texture_cache::testing::gpu_permit::with_device_mib`
underneath); a test that requests its own `wgpu` device holds
`iced_texture_cache::testing::gpu_permit::acquire()` until the device has
dropped. Under the `gpu` nextest profile at most four GPU tests run at once
(the `gpu` test group), each with a time limit; close programs that hold
much video memory (games) first.

## Errors and logging

- Programming errors (adding a page twice, a message of the wrong type, a
  non-finite animation target): `debug_assert!` plus `log::error!`, then a
  documented degradation in release builds.
- Environmental problems (no GPU adapter, an oversize texture): `log::warn!`
  and degrade (fall back, draw inline).
- Broken invariants: `unreachable!`/`expect` with a message.
- Log records carry no hand-written crate prefix; `log` records the module
  path.

## Documentation layout

- `docs/design/` holds short, current, path-accurate design notes. Update the
  matching note when you move or rename a file.
- `docs/known-issues.md` lists what is known not to work, with the reason.
  Add an entry when a limitation ships, and remove it when it is fixed.
- Working documents for in-progress rewrites are not checked in; only the
  design notes above and this file describe the project.
- Docs, comments and the CHANGELOG describe current behaviour and its reason
  in plain words. They do not cite decision numbers, review rounds or working
  notes that are not in the repository; that history lives in git.
- `CHANGELOG.md` entries are written for applications: what changed for a
  user of the crate (added, changed, removed, fixed), with migration hints
  for breaking changes. Internal refactors and test changes are left out.
