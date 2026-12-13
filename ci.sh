#!/usr/bin/env bash
# Local mirror of .github/workflows/ci.yml, in tiers:
#
#   ./ci.sh fast     fmt, clippy (all targets, and the library alone per
#                    backend: the production configuration) and the CPU
#                    tests (nextest, doctests). The pull-request gate.
#   ./ci.sh gpu      the GPU tests (`#[ignore]`d: they need an adapter) on
#                    each backend in CI_GPU (default `lavapipe`; also
#                    `intel`, `gl`), the nightly ones excluded.
#   ./ci.sh nightly  the long sweeps and measurements (tests in a `nightly`
#                    module) in release, CPU and GPU (lavapipe), and the
#                    benchmarks.
#   ./ci.sh [full]   fast, plus the feature matrix, docs, package and deny:
#                    the whole of ci.yml's Linux jobs but `gpu`.
#
# Runs inside the flake's dev shell so wgpu/winit system libraries are
# present. The steps run in lanes, side by side (CI_LANES picks lanes by
# name). Every lane logs to <target>/ci-logs/<lane>.log; ci fails if any lane
# fails. Nothing outside the target directory (`CARGO_TARGET_DIR`, else
# `target`) is written or cleared by this script's own commands; the docs and
# package lanes build in directories of their own under it, so they never
# wait for the tests' cargo lock. The package lane runs cargo with a
# CARGO_HOME of its own under the target directory, seeded from the shared
# one, which it only reads. The summary at the end repeats every step's wall
# time.
#
# Tests run under cargo-nextest (.config/nextest.toml): one process per test,
# a time limit per test, tiers selected by filter. nextest does not run
# doctests, so each step has its `test --doc` twin.
#
# GPU backends (`./ci.sh gpu`, CI_GPU="lavapipe intel gl"): the Vulkan ICD
# files are looked up in VK_ICD_DIR (default the NixOS driver directory,
# /run/opengl-driver/share/vulkan/icd.d); the GL backend needs libEGL/libGL,
# from LUMINATE_GL_LIBS (prepended to the shell's LD_LIBRARY_PATH; default
# /run/opengl-driver/lib).
set -euo pipefail
cd "$(dirname "$0")"
# Every path this script builds in, logs to or clears lies under one target
# directory: `CARGO_TARGET_DIR` when set (the tests lane builds there too),
# else `target`.
target="${CARGO_TARGET_DIR:-target}"
# iced_test picks its headless backend from this variable; the software
# backend is deterministic on every machine (the gpu tier sets wgpu).
export ICED_TEST_BACKEND=tiny-skia
# Each step reports its wall time, so a slow step shows up in the log.
run() {
  echo "+ $*"
  local start=$SECONDS
  nix develop --command "$@"
  echo "= $((SECONDS - start))s: $*"
}

# The tier filters (nextest filtersets): a test is nightly when a module on
# its path is named `nightly`.
nightly='test(/(^|::)nightly::/)'
# Simulator tests in `iced_luminate`, `iced_page_router`, and `iced_animate`:
# run on tiny-skia in `lane_tests` and on wgpu in `lane_gpu`.
simulators='(package(iced_luminate) and (binary(it) or test(/^widget::/))) or (package(iced_page_router) and test(/^simulator::/)) or (package(iced_animate) and ((binary(it) and (test(/^host::/) or test(/^sized::/))) or test(/::simulator_tests::/)))'

# --- fmt ---------------------------------------------------------------------
lane_fmt() {
  run cargo fmt --all -- --check
}

# --- lint: clippy on every target, and the production configuration --------
lane_lint() {
  run cargo clippy --workspace --all-targets --all-features -- -D warnings
  # The library as users build it: `--lib` alone does not enable the
  # dev-dependencies' features (resolver 2), so `internal-testing` and the
  # test kit's backends stay off. One backend at a time, so the cfg split
  # stays warning-free. On Linux, softbuffer (behind iced_tiny_skia) needs a
  # platform feature, so each step carries `x11`.
  run cargo clippy -p iced_texture_cache --lib --no-default-features --features tiny-skia,x11 -- -D warnings
  run cargo clippy -p iced_texture_cache --lib --no-default-features --features wgpu,x11 -- -D warnings
  run cargo clippy -p iced_texture_cache --lib -- -D warnings
  run cargo clippy -p iced_animate --lib --all-features -- -D warnings
  run cargo clippy -p iced_page_router --lib --no-default-features -- -D warnings
  # iced_luminate keeps the `iced` facade, which needs an executor
  # (`thread-pool`) and, on Linux, a winit platform feature.
  run cargo clippy -p iced_luminate --lib --no-default-features --features thread-pool,tiny-skia,x11 -- -D warnings
  run cargo clippy -p iced_luminate --lib -- -D warnings
}

# --- tests: the CPU tests (the fast tier) -------------------------------------
lane_tests() {
  run cargo nextest run --workspace --all-features
  run cargo test --doc --workspace --all-features
  # The release-only fallbacks (a reused key degrades instead of asserting).
  run cargo nextest run --release -p iced_animate
  run cargo test --doc --release -p iced_animate
  # Explicit linear-colour coverage (`GAMMA_CORRECTION == true`): default
  # features enable `web-colors` (matching `iced`), so check the linear path
  # without `web-colors` here as well.
  run cargo nextest run -p iced_texture_cache -p workspace_tests --no-default-features \
    --features iced_texture_cache/wgpu,iced_texture_cache/tiny-skia,iced_texture_cache/crisp,iced_texture_cache/x11,iced_texture_cache/wayland,iced_texture_cache/canvas,iced_texture_cache/image,iced_texture_cache/svg,iced_texture_cache/internal-testing
}

# --- features: each crate alone, examples, packaging checks ------------------
lane_features() {
  export CARGO_TARGET_DIR="$target/ci-features"
  run cargo build --workspace --examples --all-features
  # Permanently guard against catch_unwind control-flow regressions.
  RUSTFLAGS="-C panic=abort" run cargo check --workspace --all-features
  run tools/check-cache-quickstart.sh
  # Each crate alone with minimal/standalone features, so feature unification
  # cannot hide a missing feature (without re-running the full suite).
  local features
  for features in "" geometry wgpu tiny-skia,x11; do
    run cargo check --release --locked -p iced_animate --lib --no-default-features --features "$features"
  done
  run cargo check -p iced_animate --tests
  run cargo check -p iced_texture_cache --tests
  run cargo clippy --all-targets -p iced_page_router --no-default-features -- -D warnings
  run cargo clippy --all-targets -p iced_luminate --no-default-features --features thread-pool,tiny-skia,x11 -- -D warnings
  # An outside consumer of `iced_luminate::widget` (renamed dependency, no
  # `iced_texture_cache` of its own), alone so nothing unifies features into
  # it: built on each backend with an executor.
  run cargo clippy -p luminate_consumer_check --all-targets -- -D warnings
  run cargo nextest run -p luminate_consumer_check
  run cargo build -p luminate_consumer_check --no-default-features --features wgpu
  run cargo clippy -p iced_texture_cache --all-targets --no-default-features \
    --features wgpu,tiny-skia,crisp,x11,wayland,canvas,image,svg,internal-testing -- -D warnings
}

# --- gpu: the GPU tests on each backend ---------------------------------------
# The environment that selects a backend's adapter.
gpu_env() {
  local icd="${VK_ICD_DIR:-/run/opengl-driver/share/vulkan/icd.d}"
  case "$1" in
    lavapipe) echo "WGPU_BACKEND=vulkan VK_ICD_FILENAMES=$icd/lvp_icd.x86_64.json" ;;
    intel) echo "WGPU_BACKEND=vulkan VK_ICD_FILENAMES=$icd/intel_icd.x86_64.json" ;;
    gl) echo "WGPU_BACKEND=gl" ;;
    *) echo "ci: no GPU backend '$1'" >&2; return 2 ;;
  esac
}

# Runs `cargo "$@"` on GPU backend `$1`, the GL libraries ahead of the dev
# shell's library path for `gl`.
gpu_cargo() {
  local backend=$1
  shift
  local -a vars
  read -r -a vars <<<"$(gpu_env "$backend")"
  local libs=""
  if [[ "$backend" == gl ]]; then
    libs="${LUMINATE_GL_LIBS:-/run/opengl-driver/lib}"
  fi
  run env "${vars[@]}" ICED_TEST_BACKEND=wgpu LUMINATE_GPU_PERMITS=on LUMINATE_GL_LIBS="$libs" \
    bash -c 'LD_LIBRARY_PATH="${LUMINATE_GL_LIBS:+$LUMINATE_GL_LIBS:}${LD_LIBRARY_PATH:-}" exec cargo "$@"' cargo "$@"
}

lane_gpu() {
  export CARGO_TARGET_DIR="$target/ci-gpu"
  local backend
  for backend in ${CI_GPU:-lavapipe}; do
    gpu_cargo "$backend" nextest run --profile gpu --workspace --all-features \
      --run-ignored only -E "not $nightly"
    # Widget, router, and animate simulator tests under `ICED_TEST_BACKEND=wgpu`.
    gpu_cargo "$backend" nextest run --profile gpu --workspace --all-features \
      -E "not $nightly and ($simulators)"
    # GPU unit and integration tests under linear colour (without `web-colors`).
    gpu_cargo "$backend" nextest run --profile gpu -p iced_texture_cache -p workspace_tests \
      --no-default-features \
      --features iced_texture_cache/wgpu,iced_texture_cache/tiny-skia,iced_texture_cache/crisp,iced_texture_cache/x11,iced_texture_cache/wayland,iced_texture_cache/canvas,iced_texture_cache/image,iced_texture_cache/svg,iced_texture_cache/internal-testing \
      --run-ignored only -E "not $nightly"
  done
}

# --- nightly: long sweeps, measurements and benchmarks, in release ----------
lane_nightly() {
  export CARGO_TARGET_DIR="$target/ci-nightly"
  run cargo nextest run --release --profile nightly --workspace --all-features \
    --run-ignored all -E "$nightly and not test(/(^|::)gpu::/)" --no-capture
  gpu_cargo lavapipe nextest run --release --profile nightly --workspace --all-features \
    --run-ignored all -E "$nightly and test(/(^|::)gpu::/)" --no-capture
  run cargo bench -p iced_luminate --bench widget_cost
}

# --- docs --------------------------------------------------------------------
lane_docs() {
  export CARGO_TARGET_DIR="$target/ci-doc"
  export RUSTDOCFLAGS="-D warnings"
  run cargo doc --workspace --no-deps --all-features
  # iced_luminate on its Linux minimum (see the lint lane): this catches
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

# --- tiers and lanes ---------------------------------------------------------
tier="${1:-full}"
case "$tier" in
  fast) default_lanes="fmt lint tests" ;;
  gpu) default_lanes="gpu" ;;
  nightly) default_lanes="nightly" ;;
  full) default_lanes="fmt lint tests features docs package deny" ;;
  *)
    echo "usage: ci.sh [fast|gpu|nightly|full]" >&2
    exit 2
    ;;
esac
# CI_LANES (space-separated) runs only those lanes, e.g. `CI_LANES=package`.
# A run that leaves any out is not a full ci.
read -r -a lanes <<<"${CI_LANES:-$default_lanes}"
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
echo "= ${SECONDS}s: ci $tier (wall)"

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
  echo "ci $tier: ok (only lanes: ${lanes[*]})"
else
  echo "ci $tier: ok"
fi
