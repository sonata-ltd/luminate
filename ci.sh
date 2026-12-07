#!/usr/bin/env bash
# Local mirror of .github/workflows/ci.yml for the host platform: the `stable`
# job, the Linux slice of `per-crate`, `deny` and `package`. `semver`,
# `gpu` (and the macOS/Windows slices) run only on GitHub.
# Runs inside the flake's dev shell so wgpu/winit system libraries are present.
#
# The steps run in lanes, side by side: `tests` (clippy, builds and tests, in
# the target directory: `CARGO_TARGET_DIR`, else `target`), `docs` and
# `package` (each in a directory of its own under it, so they never wait for
# the tests' cargo lock), `deny` and `fmt`. Each lane runs its steps in order
# and logs to <target>/ci-logs/<lane>.log; ci fails if any lane fails.
# Nothing outside the target directory is written or cleared by this
# script's own commands: the package lane runs cargo with a CARGO_HOME of its
# own under the target directory, seeded from the shared one, which it only
# reads (see `lane_package`). So two runs with different CARGO_TARGET_DIRs
# share no state but cargo's shared registry, read-only to ci.sh (the other
# lanes' cargo may still download into it, under cargo's own lock). The
# summary at the end repeats every step's wall time.
#
# Tests run under cargo-nextest (.config/nextest.toml): all the tests of a
# step's binaries share one pool instead of each binary waiting for its
# slowest test. ci.yml runs the same tests with `cargo test`. nextest does
# not run doctests, so each `nextest run` step has its `test --doc` twin
# with the same packages and features.
set -euo pipefail
cd "$(dirname "$0")"
# Every path this script builds in, logs to or clears lies under one target
# directory: `CARGO_TARGET_DIR` when set (the tests lane builds there too),
# else `target`.
target="${CARGO_TARGET_DIR:-target}"
# iced_test picks its headless backend from this variable; the software
# backend is deterministic on every machine (the `gpu` CI job runs wgpu).
export ICED_TEST_BACKEND=tiny-skia
# Each step reports its wall time, so a slow step shows up in the log.
run() {
  echo "+ $*"
  local start=$SECONDS
  nix develop --command "$@"
  echo "= $((SECONDS - start))s: $*"
}

# --- tests: stable, then per-crate (Linux slice) -----------------------------
lane_tests() {
  run cargo clippy --workspace --all-targets --all-features -- -D warnings
  run cargo nextest run --workspace --all-features
  run cargo test --doc --workspace --all-features
  run cargo build --workspace --examples --all-features
  # Permanently guard against catch_unwind control-flow regressions.
  RUSTFLAGS="-C panic=abort" run cargo check --workspace --all-features
  run tools/check-cache-quickstart.sh

  # The release-only fallbacks (a reused key degrades instead of asserting).
  run cargo nextest run --release -p iced_animate
  run cargo test --doc --release -p iced_animate

  # Each crate alone with minimal/standalone features, so feature unification
  # cannot hide a missing feature (without re-running the full workspace suite).
  local features
  for features in "" geometry wgpu tiny-skia,x11; do
    run cargo check --release --locked -p iced_animate --lib --no-default-features --features "$features"
  done
  run cargo check -p iced_animate --tests
  run cargo check -p iced_texture_cache --tests
  # One backend alone, under clippy so the cfg split stays warning-free. On
  # Linux, softbuffer (behind iced_tiny_skia) needs a platform feature, so the
  # tiny-skia-only step carries `x11` here; ci.yml runs plain `tiny-skia` on
  # macOS/Windows and `wgpu` alone everywhere.
  run cargo clippy -p iced_texture_cache --all-targets --no-default-features --features tiny-skia,x11 -- -D warnings
  run cargo clippy -p iced_texture_cache --all-targets --no-default-features --features wgpu -- -D warnings
  run cargo clippy --all-targets -p iced_page_router --no-default-features -- -D warnings
  # iced_luminate keeps the `iced` facade, which needs an executor (`thread-pool`) and,
  # on Linux, a winit platform feature; ci.yml runs plain `thread-pool,tiny-skia`
  # on macOS/Windows. (Its doc step is in the docs lane.)
  run cargo clippy --all-targets -p iced_luminate --no-default-features --features thread-pool,tiny-skia,x11 -- -D warnings
  # An outside consumer of `iced_luminate::widget` (renamed dependency, no
  # `iced_texture_cache` of its own), alone so nothing unifies features into
  # it: built on each backend with an executor.
  run cargo clippy -p luminate_consumer_check --all-targets -- -D warnings
  run cargo build -p luminate_consumer_check --no-default-features --features wgpu
  # Explicit `iced/web-colors` coverage (`GAMMA_CORRECTION == false`): no
  # workspace crate enables `web-colors` by default so `--all-features` keeps
  # gamma-correct linear colour; activate `iced_wgpu/web-colors` explicitly
  # here (the `gpu` CI job runs the matching GPU storage tests).
  run cargo clippy -p iced_texture_cache --all-targets --features iced_wgpu/web-colors -- -D warnings
  run cargo nextest run -p iced_texture_cache --lib --features iced_wgpu/web-colors
  run cargo nextest run -p iced_texture_cache -p workspace_tests --test gradient_storage --features iced_wgpu/web-colors
}

# --- docs --------------------------------------------------------------------
lane_docs() {
  export CARGO_TARGET_DIR="$target/ci-doc"
  export RUSTDOCFLAGS="-D warnings"
  run cargo doc --workspace --no-deps --all-features
  # iced_luminate on its Linux minimum (see the tests lane): this catches
  # links to feature-gated items.
  run cargo doc -p iced_luminate --no-deps --no-default-features --features thread-pool,tiny-skia,x11
  # docs.rs-equivalent builds: each crate alone with its docs.rs feature set, so
  # a backend without a Linux platform feature is caught here.
  run cargo doc -p iced_animate --no-deps --all-features
  run cargo doc -p iced_texture_cache --no-deps --features wgpu,tiny-skia,image,svg,canvas
  run cargo doc -p iced_page_router --no-deps --all-features
  run cargo doc -p iced_luminate --no-deps --all-features
}

# --- deny --------------------------------------------------------------------
lane_deny() {
  run cargo deny check
}

# --- fmt ---------------------------------------------------------------------
lane_fmt() {
  run cargo fmt --all -- --check
}

# --- package -----------------------------------------------------------------
# One multi-package dry run: cargo resolves the workspace's path dependencies
# against each other (a single-crate dry run of anything but iced_animate
# fails until the others are on crates.io) and verifies every package builds
# from its packaged files (fonts and OFL.txt included).
#
# The verification builds each crate against the others as registry crates,
# and cargo treats a registry crate as immutable: an earlier dry run's
# extracted sources under registry/src are reused as they are, and so is its
# compiled library, whose fingerprint does not look at the sources. Both go
# stale as soon as a crate's API changes, so this run clears its own: the
# packaged tarballs, this workspace's extractions (and nothing else) and the
# workspace crates' artifacts in a target directory of its own, where the
# dependencies stay built.
#
# All of that lives under the target directory: the lane runs cargo with its
# own CARGO_HOME, `<target>/publish-dry-run/cargo-home`, so the extractions
# it clears are its own and a concurrent ci run (another CARGO_TARGET_DIR)
# or build never loses a crate it is compiling. Each run first seeds that
# home from the shared one (`${CARGO_HOME:-$HOME/.cargo}`): the registry's
# index and downloaded `.crate` files, copied where the shared copy is newer
# (timestamps kept, so a file copied while cargo was still writing it is
# copied again once it changes), and the shared `config.toml` if any (never
# credentials). The shared home is only read. The dry run then runs ONLINE:
# `cargo publish` always contacts the registry, so it cannot run offline;
# what the seed lacks it downloads into the lane's own home. (This assumes a
# cargo that does not live in CARGO_HOME, as the flake's does; a rustup
# install would need its `bin` reachable.)
lane_package() {
  local crates=(iced_animate iced_texture_cache iced_page_router iced_luminate)
  local package_target="$target/publish-dry-run"
  local shared_home="${CARGO_HOME:-$HOME/.cargo}"
  local home
  home="$(cd -- "$target" && pwd)/publish-dry-run/cargo-home"
  mkdir -p "$home/registry"
  local part
  for part in index cache; do
    if [[ -d "$shared_home/registry/$part" ]]; then
      cp -R --update --preserve=timestamps -- "$shared_home/registry/$part" "$home/registry/"
    fi
  done
  if [[ -f "$shared_home/config.toml" ]]; then
    cp --update --preserve=timestamps -- "$shared_home/config.toml" "$home/config.toml"
  fi
  local registry_src="$home/registry/src"
  local stale=("$package_target/package")
  local crate path
  for crate in "${crates[@]}"; do
    stale+=("$registry_src"/*/"$crate"-[0-9]*)
    stale+=("$package_target"/debug/deps/{lib,}"$crate"-*)
    stale+=("$package_target"/debug/{.fingerprint,build}/"$crate"-*)
  done
  for path in "${stale[@]}"; do
    # An unmatched glob stays as written and names nothing.
    if [[ -e "$path" ]]; then
      echo "- $path"
      rm -rf -- "$path"
    fi
  done
  CARGO_HOME="$home" CARGO_TARGET_DIR="$package_target" run cargo publish --dry-run -p iced_animate -p iced_texture_cache -p iced_page_router -p iced_luminate --allow-dirty
  CARGO_HOME="$home" CARGO_TARGET_DIR="$package_target" run tools/check-packaged-tests.sh "$package_target/package"
}

# --- lanes -------------------------------------------------------------------
# CI_LANES (space-separated) runs only those lanes, e.g. `CI_LANES=package`;
# by default all of them. A run that leaves any out is not a full ci.
read -r -a lanes <<<"${CI_LANES:-tests docs package deny fmt}"
for lane in "${lanes[@]}"; do
  if ! declare -F "lane_$lane" >/dev/null; then
    echo "ci: no lane '$lane'" >&2
    exit 2
  fi
done
logs="$target/ci-logs"
mkdir -p "$logs"
# Job control: each lane gets a process group of its own, so an interrupt
# stops every lane's cargo too, and nothing outside this script.
set -m
declare -A pid
stop_lanes() {
  local lane
  for lane in "${!pid[@]}"; do
    kill -TERM -- "-${pid[$lane]}" 2>/dev/null || true
  done
}
trap 'stop_lanes; exit 130' INT TERM
start=$SECONDS
for lane in "${lanes[@]}"; do
  # A lane is a subshell under `set -e`: its first failing step ends it.
  ("lane_$lane") >"$logs/$lane.log" 2>&1 &
  pid[$lane]=$!
  echo "lane $lane: started, log $logs/$lane.log"
done

failed=()
for lane in "${lanes[@]}"; do
  if wait "${pid[$lane]}"; then
    echo "lane $lane: ok after $((SECONDS - start))s"
  else
    echo "lane $lane: FAILED after $((SECONDS - start))s"
    failed+=("$lane")
  fi
done

echo
echo "step times:"
for lane in "${lanes[@]}"; do
  sed -n "s/^= /  [$lane] /p" "$logs/$lane.log"
done
echo "= ${SECONDS}s: ci (wall)"

if ((${#failed[@]})); then
  for lane in "${failed[@]}"; do
    echo
    echo "--- lane $lane failed; last 60 lines of $logs/$lane.log ---"
    tail -n 60 "$logs/$lane.log"
  done
  echo "ci: FAILED (${failed[*]})"
  exit 1
fi
if [[ -n "${CI_LANES:-}" ]]; then
  echo "ci: ok (only lanes: ${lanes[*]})"
else
  echo "ci: ok"
fi
