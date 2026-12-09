#!/usr/bin/env bash
# Compile the cache README application with each advertised quickstart manifest.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
CARGO_TARGET_DIR=$(realpath -m "${CARGO_TARGET_DIR:-target}")
export CARGO_TARGET_DIR
mkdir -p "$CARGO_TARGET_DIR"
app=$(mktemp -d "$CARGO_TARGET_DIR/cache-quickstart.XXXXXX")
trap 'rm -rf -- "$app"' EXIT

# Take the requested fenced block from the named README section.
example() {
    awk -v heading="$2" -v fence="\`\`\`$3" '
        $0 == heading { section = 1; next }
        section && /^#+ / && !block { exit }
        section && $0 == fence && !block { block = 1; next }
        block && $0 == "```" { found = 1; exit }
        block { print }
        END {
            if (!found) {
                print FILENAME ": missing " fence " block under " heading > "/dev/stderr"
                exit 1
            }
        }
    ' "$1"
}

mkdir "$app/src"
example texture_cache/README.md '## Minimal example' rust,no_run > "$app/src/main.rs"

check_recipe() {
    echo "Checking $1 quickstart"
    cp Cargo.lock "$app/Cargo.lock"
    cat > "$app/Cargo.toml" <<'TOML'
[workspace]
[package]
name = "cache_quickstart"
version = "0.0.0"
edition = "2024"
TOML
    example "$1" "$2" toml >> "$app/Cargo.toml"
    # Keep the documented version constraint and resolve it to this checkout.
    cat >> "$app/Cargo.toml" <<TOML
[patch.crates-io]
iced_texture_cache = { path = "$root/texture_cache" }
TOML
    # Fail immediately if [patch.crates-io] was ignored (e.g. stale README
    # version) instead of silently resolving iced_texture_cache from crates.io.
    local pkgid
    pkgid=$(cargo pkgid --manifest-path "$app/Cargo.toml" iced_texture_cache)
    if [[ "$pkgid" != path+file://* || "$pkgid" == registry+* ]]; then
        echo "$1: quickstart resolved iced_texture_cache to '$pkgid' instead of local checkout (stale README version?)" >&2
        exit 1
    fi
    cargo check --manifest-path "$app/Cargo.toml"
}

check_recipe README.md '### Cache and animate widget subtrees'
check_recipe texture_cache/README.md '## Minimal example'
