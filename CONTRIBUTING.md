# Contributing

## Before every commit

Run `./ci.sh`. It enters `nix develop` and runs formatting, Clippy with
warnings denied, tests, README doctests, rustdoc, feature checks, and
`cargo deny`. CI also checks other operating systems, and
`cargo-semver-checks` on tags. Never force-push shared branches.

`ci.sh` runs the tests with `cargo nextest run` (in the dev shell; settings
in `.config/nextest.toml`), which runs every test in its own process and the
tests of all binaries side by side. nextest does not run doctests, so each
nextest step is followed by `cargo test --doc` with the same packages and
features. A test must therefore not rely on another test having run in the
same process; plain `cargo test` still runs the same tests.

`ci.sh` builds and logs under `CARGO_TARGET_DIR` (else `target`), so runs
with different target directories can go side by side. Its package lane
(`cargo publish --dry-run`) needs the network and uses a cargo home of its
own under the target directory, seeded from yours, which it only reads.
`CI_LANES="package fmt"` runs only the named lanes (not a full ci).

The package lane checks the unit and integration tests in each archive with default
and all features. It also runs the animation doctests in both configurations.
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
internal dependencies are declared as `version = "0.1.0", path = "…"` in
`[workspace.dependencies]` and the lockstep release keeps them in sync.
`luminate_examples_support` is never published. Before 1.0, breaking changes are
acceptable and are listed in `CHANGELOG.md` under **Changed**/**Removed**.
See `RELEASING.md` for the publish order.

## Code

- New behaviour comes with a test; a bug fix comes with the test that would
  have caught it. Unit tests live inline in the module; black-box tests in
  `tests/`.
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

Run the ignored GPU suite with libtest:

```sh
LUMINATE_GPU_PERMITS=on cargo test --workspace --all-features -- --ignored
```

Each participating headless `wgpu` renderer reserves one device slot and
its estimated video memory. The `on` setting allows 48 devices sharing
3 072 MiB. Set `LUMINATE_GPU_PERMITS` (positive slot count, `on`, or `off`)
and `LUMINATE_GPU_VRAM_MIB` (MiB limit, or `off`) to tune concurrency;
optional `LUMINATE_GPU_DEVICE_MIB`, `LUMINATE_GPU_PERMIT_DIR`,
`LUMINATE_GPU_PERMIT_TIMEOUT`, and `LUMINATE_GPU_PERMIT_LOG` control the
per-device estimate, lock directory, timeout, and trace log. A test whose
renderer draws large textures builds it inside
`iced_texture_cache::testing::gpu_permit::with_device_mib`; a test that
requests its own `wgpu` device holds
`iced_texture_cache::testing::gpu_permit::acquire()` until the device has
dropped. GPU test binaries are run one after another by default (the
sequential mode), which also isolates a GPU failure; close programs that
hold much video memory (games) first.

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
- Working documents for in-progress rewrites are not checked in; only the
  design notes above and this file describe the project.
