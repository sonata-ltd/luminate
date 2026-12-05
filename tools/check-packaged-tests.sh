#!/usr/bin/env bash
# Run after the multi-crate publish dry run, which unpacks the verified tarballs here.
set -euo pipefail
package_dir=$(realpath "${1:?expected the Cargo package directory}")
CARGO_TARGET_DIR=$(realpath "${CARGO_TARGET_DIR:-target}")
export CARGO_TARGET_DIR
scratch=$(mktemp -d "$package_dir/test-workspaces.XXXXXX")
trap 'rm -rf -- "$scratch"' EXIT

crates=(iced_animate iced_texture_cache iced_page_router iced_luminate)
for crate in "${crates[@]}"; do
    mkdir "$scratch/$crate"
    cp -R -- "$package_dir/$crate"-[0-9]*/ "$scratch/$crate/package"
done

# Both crates ship widget code adapted from iced.
for crate in iced_texture_cache iced_luminate; do
    cmp -- "$(dirname -- "${BASH_SOURCE[0]}")/../texture_cache/LICENSE-iced" "$scratch/$crate/package/LICENSE-iced"
done

for crate in "${crates[@]}"; do
    cd "$scratch/$crate"
    # Each extracted package has its own workspace and lockfile. Resolve the
    # unpublished sibling versions against the other extracted packages.
    cp package/Cargo.lock Cargo.lock
    cat > Cargo.toml <<'TOML'
[workspace]
members = ["package"]
resolver = "2"
TOML
    case "$crate" in
        iced_texture_cache) peers=(iced_animate) ;;
        iced_luminate) peers=(iced_animate iced_texture_cache iced_page_router) ;;
        *) peers=() ;;
    esac
    if ((${#peers[@]})); then
        echo '[patch.crates-io]' >> Cargo.toml
        for peer in "${peers[@]}"; do
            echo "$peer = { path = \"../$peer/package\" }" >> Cargo.toml
        done
    fi
    cargo check -p "$crate" --tests
    cargo check -p "$crate" --tests --all-features
    if [[ "$crate" == iced_animate ]]; then
        cargo test -p "$crate" --doc
        cargo test -p "$crate" --doc --all-features
    fi
done
