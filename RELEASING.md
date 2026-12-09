# Releasing

The four published crates (`iced_animate`, `iced_texture_cache`,
`iced_page_router`, `iced_luminate`) are released together, with the same
version. The other workspace members (`luminate_examples_support`,
`luminate_consumer_check`, `gradient_reference`, `filter_reference`,
`workspace_tests`, `luminate_testkit`) are `publish = false` and never
released.

## Before the release

1. Work from a clean checkout of `master`, with CI green on the commit to be
   released.
2. Run `./ci.sh` and `./ci.sh gpu` (on a machine with a GPU or Mesa's
   lavapipe), and `./ci.sh nightly` where appropriate for long sweeps and
   measurements. The `package` lane runs the multi-package
   `cargo publish --dry-run`, which resolves the path dependencies together.
3. Update `CHANGELOG.md`: rename `[Unreleased]` to the new version and date,
   start a new empty `[Unreleased]` section, and check that every breaking
   change is listed under **Changed** or **Removed**. Move user-facing items
   that are still open into `docs/known-issues.md`.
4. Bump `version` in `[workspace.package]` and the pinned internal versions in
   `[workspace.dependencies]` (`iced_animate = "=X.Y.Z"`,
   `iced_texture_cache = "=X.Y.Z"`, `iced_page_router = "X.Y.Z"`). The
   `iced_animate` and `iced_texture_cache` pins are exact on purpose: the
   crates above them use their `#[doc(hidden)]` internals, which carry no
   semver promise across versions. When the minor or major version changes,
   update the `"X.Y"` dependency snippets in all five READMEs (`README.md`,
   `animate/README.md`, `texture_cache/README.md`, `router/README.md`,
   `luminate/README.md`) and verify `tools/check-cache-quickstart.sh`.
5. Check that `rust-version` in `[workspace.package]` is still the toolchain
   CI tests with.
6. Commit as `chore(release): vX.Y.Z`.

## Publishing

Publish in dependency order, waiting for each crate to appear in the index
before the next:

1. `cargo publish -p iced_animate`
2. `cargo publish -p iced_texture_cache` and `cargo publish -p iced_page_router`
   (independent of each other)
3. `cargo publish -p iced_luminate`

Then tag the release commit `vX.Y.Z` and push the tag; the tag runs the CI
workflow, including its `semver` job (`cargo-semver-checks` against the
versions on crates.io). Once a version has been published, run
`cargo semver-checks` locally before step 1 of the next release too, so a
break that is not listed in the CHANGELOG is caught before it ships. Before
the first release there is no baseline.

## After publishing

Check the docs.rs builds of all four crates (`iced_animate` and `iced_luminate`
build with `all-features = true`, `iced_texture_cache` builds with
`features = ["wgpu", "tiny-skia", "image", "svg", "canvas"]`, and
`iced_page_router` has no features), and that the README badges and links
resolve.
