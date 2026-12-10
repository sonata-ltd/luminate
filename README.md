# Luminate

[![CI](https://github.com/sonata-ltd/luminate/actions/workflows/ci.yml/badge.svg)](https://github.com/sonata-ltd/luminate/actions/workflows/ci.yml)
[![License: LGPL 2.1 or later](https://img.shields.io/badge/license-LGPL--2.1%2B-blue.svg)](https://github.com/sonata-ltd/luminate/blob/master/LICENSE)

Animation, texture caching, page routing, and a design kit for
[iced](https://iced.rs) 0.14. Each crate is a normal dependency and does not
require an iced fork.

| Crate | | | Purpose |
|---|---|---|---|
| `iced_animate` | [![crates.io](https://img.shields.io/crates/v/iced_animate.svg)](https://crates.io/crates/iced_animate) | [![docs.rs](https://docs.rs/iced_animate/badge.svg)](https://docs.rs/iced_animate) | Tree-external animation engine: keyed springs, eases, CSS keyframes with `add`/`accumulate` composition, iteration accumulation, multi-animation stacking (`Anim::compose`, `TransformPose::compose`, `Discrete<T>`), and CSS scroll-/view-progress timelines (`ScrollTimeline`, `ViewTimeline`, `TimelineRegistry`), resolved inside widgets; CSS values (transforms, gradients, filters, shadows, blend modes, clip-paths, masks, decorative strokes and dashed paths) as backend-free arithmetic. |
| `iced_texture_cache` | [![crates.io](https://img.shields.io/crates/v/iced_texture_cache.svg)](https://crates.io/crates/iced_texture_cache) | [![docs.rs](https://docs.rs/iced_texture_cache/badge.svg)](https://docs.rs/iced_texture_cache) | Compositing layers (`Layer`: 2D/3D transforms, CSS filters and `backdrop-filter`, CSS `box-shadow` and `text-shadow`, CSS `mix-blend-mode` / `isolation`, `clip-path`, `mask`, CSS gradients, analytic decorative strokes, glass, scroll-driven animations, and composed multi-layer animations) with render-to-texture caching, and the renderer/compositor that make it possible. |
| `iced_page_router` | [![crates.io](https://img.shields.io/crates/v/iced_page_router.svg)](https://crates.io/crates/iced_page_router) | [![docs.rs](https://docs.rs/iced_page_router/badge.svg)](https://docs.rs/iced_page_router) | Type-erased page router with history, lifecycle, snapshots and a shared-state registry. |
| `iced_luminate` | [![crates.io](https://img.shields.io/crates/v/iced_luminate.svg)](https://crates.io/crates/iced_luminate) | [![docs.rs](https://docs.rs/iced_luminate/badge.svg)](https://docs.rs/iced_luminate) | The Luminate design kit: theme, pre-styled builders and widgets built on the three crates above. |

## Getting started

Choose the crate that matches your needs:

### Animate stock widgets

Use springs and eases without sending a message for every frame:

```toml
[dependencies]
iced = "0.14"
iced_animate = "0.2"
```

### Cache and animate widget subtrees

This crate provides the iced renderer, so views return
`iced_texture_cache::Element`. It re-exports `iced_animate` as
`iced_texture_cache::iced_animate` and automatically adapts to `iced`'s
`web-colors` feature via Cargo feature unification (disable `iced`'s default
features and omit `web-colors` if you want gamma-correct linear blending on
wgpu):

```toml
[dependencies]
iced = "0.14"
iced_texture_cache = "0.2"
```

### Add pages with history and lifecycle

This crate does not depend on the animation or texture crates:

```toml
[dependencies]
iced = "0.14"
iced_page_router = "0.2"
```

### Use the whole kit

One dependency re-exports `iced` and the other three crates:

```toml
[dependencies]
iced_luminate = "0.2"
```

All four crates are released together with the same version.

## Examples

Run with `cargo run -p <crate> --example <name>` (add `--features tokio` for
`iced_luminate`'s `overview`).

| Crate | Example | Shows | Environment |
|---|---|---|---|
| `iced_animate` | `tiers` | paint and layout tiers, keys, sets, springs vs eases, enter/exit | `ANIM_AUTOPLAY=1` flips every 1.5 s |
| `iced_texture_cache` | `compositor` | translate/scale/opacity of cached textures, auto-invalidate, nesting | `ANIM_AUTOPLAY=1` |
| `iced_texture_cache` | `pager` | `Pager` sliding between pages of different heights | `ANIM_AUTOPLAY=1` |
| `iced_texture_cache` | `cache_benchmark` | a heavy scene cached vs direct, `PixelSnap`, `FilterQuality`, supersampling, the z-order rule (all knobs in-UI) | `BENCH_LOG=1` prints statistics to stderr |
| `iced_texture_cache` | `genie` | twelve panels comparing `Layer::genie` across `target_width` values and screen-space corner rounding | none |
| `iced_texture_cache` | `transform` | `Layer::transform` driven by `Motion::to`: rotation, skew, mirror, mismatched list, and a turned button | `ANIM_AUTOPLAY=1` |
| `iced_texture_cache` | `transform3d` | `Layer::transform_style(TransformStyle::Preserve3d)`: crossing 3D cards, depth-ordered hit-testing, hidden backface | none |
| `iced_luminate` | `overview` | the kit's builders (buttons, inputs with error bubbles, dropdown, collapsible sidebar, header, card, pager, progress bar, tabs, table), typography and animated weight, SVG, gradients, CSS filters, snapshots, theme, motion tiers, and routers (`--features tokio`) | none |

`ICED_BACKEND=wgpu|tiny-skia` forces a backend for any of them;
`WGPU_BACKEND=gl` runs the wgpu renderer on OpenGL (desktop GL 4.3 or
GLES 3.1 and later).
`RUST_LOG=info` logs the adapter and surface format (the examples install
`env_logger`; an application has to install a `log` backend itself).

`luminate_examples_support` also holds `window_publication_probe`, a
self-checking probe of cross-window publication in iced's real run loop
(`cargo run -p luminate_examples_support --example window_publication_probe`);
it is a diagnostic, not documentation.

## Development

```sh
nix develop       # dev shell with the wgpu/winit system libraries
./ci.sh fast      # fmt, clippy -D warnings, the CPU tests and doctests: the pull-request gate
./ci.sh gpu       # the GPU tests on lavapipe (CI_GPU="lavapipe intel gl" picks backends)
./ci.sh nightly   # the long sweeps and measurements in release, and the benchmarks
./ci.sh           # fast, plus per-crate feature checks, rustdoc, publish dry-run, cargo-deny
```

The tests run under [cargo-nextest](https://nexte.st) (in the dev shell).
`./ci.sh` mirrors the `fast`, Linux `per-crate`, `check`, `deny` and
`package` jobs of the GitHub workflow, including the multi-package
`cargo publish --dry-run`. The workflow also runs `per-crate` on Linux,
macOS and Windows, an `msrv` check on Rust 1.99, `cargo-semver-checks`
(`semver`) on tags, `gpu` on Mesa's lavapipe (Vulkan) and GL, and `nightly`
on a schedule.

See [CONTRIBUTING.md](https://github.com/sonata-ltd/luminate/blob/master/CONTRIBUTING.md)
and [RELEASING.md](https://github.com/sonata-ltd/luminate/blob/master/RELEASING.md).
Design notes live in
[docs/design](https://github.com/sonata-ltd/luminate/blob/master/docs/design).
Measurements are in
[texture_cache/BENCHMARKS.md](https://github.com/sonata-ltd/luminate/blob/master/texture_cache/BENCHMARKS.md);
changes in [CHANGELOG.md](https://github.com/sonata-ltd/luminate/blob/master/CHANGELOG.md).

## License

LGPL 2.1 or later. See [LICENSE](https://github.com/sonata-ltd/luminate/blob/master/LICENSE). `iced_texture_cache` adapts `iced_widget::Stack` under the MIT licence (see [texture_cache/LICENSE-iced](https://github.com/sonata-ltd/luminate/blob/master/texture_cache/LICENSE-iced)). `iced_luminate` ships widget code adapted from iced under the same MIT licence (`luminate/LICENSE-iced`) and bundles the Inter font under the SIL Open Font License 1.1 (`OFL.txt` next to the font files).
