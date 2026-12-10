# `iced_luminate`

The Luminate design kit for [iced](https://iced.rs) 0.14. It provides a theme,
pre-styled builders that `Luminate` hands out, and the widgets they are made
of. It re-exports `iced_animate`, `iced_texture_cache`, and `iced_page_router`,
so an application needs one dependency line.

## Minimal example

```rust,no_run
use iced_luminate::iced;
use iced_luminate::widget::{column, text};
use iced_luminate::{Element, Luminate};

struct App {
    luminate: Luminate,
    clicks: u32,
}

#[derive(Debug, Clone)]
enum Message {
    Clicked,
}

impl App {
    fn update(&mut self, message: Message) {
        match message {
            Message::Clicked => self.clicks += 1,
        }
    }

    fn view(&self) -> Element<'_, Message> {
        column![
            // A pre-styled builder: the theme's tokens are its defaults, and
            // every builder call made afterwards overrides them.
            self.luminate.button("Click").on_press(Message::Clicked),
            text(format!("clicked {}", self.clicks)),
        ]
        .into()
    }
}

fn main() -> iced::Result {
    let luminate = Luminate::new();
    let kit = luminate.clone();

    // iced's application builder, with the bundled fonts loaded, the kit's
    // theme and default font set, and the view hosted in the kit's engine.
    luminate
        .application(
            move || App { luminate: kit.clone(), clicks: 0 },
            App::update,
            App::view,
        )
        .title("Luminate")
        .run()
}
```

Add to `Cargo.toml`:

```toml
[dependencies]
iced_luminate = "0.2"
```

## Concepts

### `Luminate`

`Luminate::new()` (or `with_theme(Theme::DARK)`) holds a `Theme` and a `Motion`
engine. It is `Clone`, and clones share both, so pages can keep their own
copy and everything animates off one clock. `theme()` and `motion()` expose
the parts, so a page animates its own values against `luminate.motion()`.

`Luminate::application(boot, update, view)` returns iced's application
builder with the kit wired in: it loads the bundled fonts, sets the kit's
theme and Inter as the default font, and wraps the view in the engine's
host. Every other option of iced's builder (`title`, `subscription`, …)
still applies. Without it, call `Luminate::load_fonts()` before the
application starts, return `*luminate.theme()` from the application's
`theme`, and wrap the root of the view in `luminate.host(..)` yourself:
nothing animates without a host.

### Entry points

`iced_luminate::application` and `iced_luminate::daemon` are iced's
`application` and `daemon` (they return iced's own builder) with every
window's view in its publication scope, so a texture published in one window
wakes the windows that read it. A daemon's publishers are keyed by the
window's `window::Id`. `Luminate::application` is built on
`iced_luminate::application`.

### The kit's builders

Each `Luminate` method returns a builder with the theme's tokens already
applied; any builder call the application makes afterwards overrides the
token it sets. Builders convert into an `Element` with `.into()`. The
composite controls have their own builder types in `kit`:

* `luminate.button("Save")` and `luminate.icon_button(icon)` (`kit::Button`):
  `.hierarchy(ButtonHierarchy::Secondary)`, `.size(ButtonSize::Large)`,
  `.icon(handle)`, `.label(..)`, `.padding(..)`, `.width(..)`,
  `.align_x(..)`, `.on_press(msg)`, `.default_interaction()`, `.flat()`,
  `.style(..)`. Labels are centred by default; with `.icon(handle)` the label
  starts right after the icon and the size's `icon_spacing`.
* `luminate.input(placeholder, value)` (`kit::Input`): `.on_input(..)`,
  `.on_submit(..)`, `.label(..)`, `.hint(..)`, `.error(Some(msg))` (shown in
  an error bubble), `.secure(true)`, metrics and `.style(..)`.
* `luminate.dropdown(&options, selected, on_select)` (`kit::Dropdown`): a
  `widget::Dropdown` styled as a Luminate input, with `.label(..)`,
  `.hint(..)`, `.error(..)`, `.action(..)` and every `widget::Dropdown`
  builder method.
* `luminate.card(title)` (`kit::Card`): `.content(..)`, `.controls(..)`,
  `.no_content_screen(..)`, `.background_shadow(bool)`,
  `.decorations(bool)`, `.clip(bool)`. A card holds one content element;
  pages that slide are a `luminate.pager(..)` passed as that content.
* `luminate.tabs(["A", "B"])` (`kit::Tabs`): `.active(i)`, `.on_select(..)`;
  every pushed label is a tab.
* `luminate.progress_bar(0.0..=100.0, value)` (`kit::ProgressBar`), iced's
  range/value API: `.length(..)`, `.girth(..)`, `.vertical()`,
  `.indeterminate(true)`, `.errored(true)`, `.show_progress(true)` for a
  percentage, and `.smoothed()` to animate the filled fraction on the kit's
  engine (`animate::curves::QUICK` by default, `.smoothing_curve(curve)` to
  change it). An error takes precedence over indeterminate mode.
* `luminate.sidebar(children)`, `luminate.header(children)`,
  `luminate.table(columns, rows)` and `luminate.pager(pages)` return the
  widgets themselves (`widget::Sidebar`, `widget::Header`, `widget::Table`,
  `iced_texture_cache::Pager`), pre-styled and on the kit's engine.

### Theme

`theme::Theme` is a value of every colour, metric and `TextStyle` the kit
draws with (`Theme::LIGHT`, `Theme::DARK`). Luminate has one theme: it
implements `iced::theme::Base`, the `Catalog`s of the stock widgets (button,
text input, container, text, svg, scrollable, rule, checkbox, toggler, slider,
radio, pick list, combo box, menu, pane grid, progress bar, text editor) and
the `Catalog` of every kit widget, so one theme styles everything and any stock
widget can sit inside an `iced_luminate::Element`, which is typed with it.
The kit widgets implement their `Catalog`s for this theme only.
Customise it with struct update syntax, such as
`Theme { name: "Mine", ..Theme::LIGHT }`. Give each look a distinct `name`
so iced can detect theme changes. You can also derive a look from a palette
with `Theme::light` or `Theme::dark`.
`theme::palette` holds the colour scales, `theme::typography` the type scale.

### Fonts

The kit ships Inter (variable, upright and italic) under the SIL Open Font
License 1.1 (feature `bundled-font`, on by default). `Luminate::load_fonts()`
registers them with iced's text stack (call it before the application starts;
`Luminate::application` does); `typography::FONT` is the matching
`iced::Font` for `default_font`. The licence text is at
<https://github.com/sonata-ltd/luminate/blob/master/luminate/src/theme/typography/assets/OFL.txt>.
With `bundled-font` off, `FAMILY` still names the family and you provide the
files.

### Router and compositing

`iced_luminate::router` is `iced_page_router`; `iced_luminate::Router` is
`Router<Luminate, Theme, Renderer>`, i.e. pages receive the `Luminate` as their
context. `iced_luminate::texture` is `iced_texture_cache`, and the
compositing vocabulary (`Layer`, `Frosted`, `Pager`, `Stack`, `Publishing`,
`GradientLayer`, `DecorationLayer` / `decoration(..)`, `DecorationPaint`,
`DecorationCache`, `DecorationRenderer`, `TextureCache`, `Backdrop`,
`RootBackdrop`, `NamedBackdrop`, `Corners`, CSS filters, CSS `box-shadow` and
`text-shadow` (`BoxShadow`, `BoxShadowList`, `TextShadow`, `TextShadowList`),
CSS compositing, clipping, and masking (`BlendMode`, `Isolation`, `ClipPath`,
`ClipShape`, `Inset`, `ShapeRadius`, `FillRule`, `MaskList`, `MaskLayer`,
`MaskSource`, `MaskMode`, `MaskComposite`, `MaskClip`, `MaskRepeat`,
`MaskSize`), decorative strokes (`DecorationLine`, `DecorationStyle`,
`StrokeCap`, `Wave`, and `DashPattern`), CSS scroll- and view-progress
timelines (`timeline`, `ScrollTimeline`, `ViewTimeline`, `TimelineRegistry`,
`AnimationRange`, `RangeOffset`, `ViewRangeName`, `ViewInset`, `ScrollAxis`,
`ScrollMetrics`, `ViewMetrics`, `Timeline`, `TimelineName`, `TimelineOptions`,
`TimelinePhase`, `TimelineSample`), CSS animation composition and stacking
(`CompositeOperation`, `IterationCompositeOperation`, `Compose`,
`AnimationOptions`, `AnimLayer`, `Discrete`, and `TransformPose`), 2D/3D
transforms, CSS gradients, and
cross-window publication) lives under
`iced_luminate::widget::compositing`, with widget
type aliases defaulting to `iced_luminate::Theme` and
`iced_luminate::Renderer`. A pager whose pages keep their layout while the
slide happens in the composite is `pager(pages).fixed_layout(true)`.

### Widgets

The kit widgets are re-exported at the root of `iced_luminate::widget`, as
iced puts its own: `Tabs`/`tabs`, `Dropdown`/`dropdown`, `Table`/`table`,
`VirtualList`/`virtual_list`, `ProgressBar`/`progress_bar`,
`FadingScrollable`/`fading_scrollable` (with `.scroll_timeline(ScrollTimeline)`
to drive scroll- and view-progress timelines directly from scroll layout and
smooth-scroll travel), `ErrorBubble`/`error_bubble`,
`MultiBorder`/`multi_border`, `PickIndicator`/`pick_indicator`,
`InteractionOverride`/`interaction_override`, `AnimatedText`/`animated_text`
(with `driven_version` layout/paint invalidation),
`Header`/`header` and `Sidebar`/`sidebar`. Their `Style`, `Status`,
`Catalog` and `StyleFn` live in their modules (`widget::tabs::Style`, …).
Sidebar and Header share their implementation in `widget::collapsible_bar`
(which also holds `Axis` and `ShadowSide`); the former has an inner
trailing-edge shade, the latter an external edge-directed shadow.

`iced_luminate::widget` is also the namespace to build views from: `column`,
`row`, `grid`, `keyed::column`, `container`, `button`, and `scrollable` (plus
`column!` and `row!`) are stock `iced::widget::*` types with type aliases
defaulting to `iced_luminate::Theme` and `iced_luminate::Renderer`; every
stock iced container works natively inside a `Layer` with
`Layer::culled_discovery(true)`. `stack` (`Stack` and `stack!`) is
`iced_texture_cache::Stack` (preserving overflow for nested layers),
`progress_bar` and `table` are Luminate's widgets (stock iced versions remain
reachable under `iced_luminate::iced::widget`), and every other iced widget is
re-exported by name. Layers and compositing live in `widget::compositing`
(with `Layer` and `layer` also re-exported directly in `widget`).

### Migrating from `iced::widget`

Change the import; the code stays:

```rust
// Before: use iced::widget::{button, column, container, row, scrollable, text};
use iced_luminate::widget::{button, column, container, row, scrollable, text};
use iced_luminate::Element;

# #[derive(Debug, Clone)] enum Message { Go }
fn view<'a>() -> Element<'a, Message> {
    container(scrollable(column![
        row![text("a"), button("go").on_press(Message::Go)],
        text("b"),
    ]))
    .padding(8)
    .into()
}
```

Styles and container types are iced's own (`widget::button::Style`,
`widget::container::Catalog`, `widget::scrollable::Direction`, …), with type
aliases defaulting to Luminate's `Theme` and `Renderer`, so closures carry
over directly. An application that styled its views with `iced::Theme`
switches to `iced_luminate::Theme::LIGHT` or `DARK`.

## Feature flags

| Feature | Default | Effect |
|---|---|---|
| `bundled-font` | yes | Embeds Inter and enables `Luminate::load_fonts()`. |
| `wgpu`, `tiny-skia` | yes | Backends, passed to `iced` and `iced_texture_cache`. |
| `crisp`, `thread-pool`, `linux-theme-detection`, `x11`, `wayland` | yes | iced's platform, executor, and text-crispness defaults, passed through. |
| `image` | no | Enables the `image` widget (`iced/image`, `iced_texture_cache/image`). |
| `canvas` | no | Enables canvas geometry and SVG path support (`iced/canvas`, `iced_texture_cache/canvas`, `iced_animate/geometry`, `iced_animate/svg-path`). |
| `tokio` | no | Enables iced's `tokio` async executor (`iced/tokio`; required by the `overview` example). |
| `hot` | no | Hot reloading (`iced/hot`). |
| `strict-assertions` | no | wgpu validation layers (`iced/strict-assertions`, `iced_texture_cache/strict-assertions`). |

SVG support is always enabled because core kit widgets draw icons with `svg`.

Gamma-correct linear colour is the default (`iced`'s `web-colors` is not
enabled by `iced_luminate`). If a downstream crate enables `iced/web-colors`
through Cargo feature unification, `iced_texture_cache` automatically adapts
its wgpu cache format and gradient encoding to match `iced_wgpu`.

## Limitations

* The theme is a value, not a trait: custom looks are a modified `Theme`, not
  a new type. `Theme::DARK` is a first pass: the light metrics on dark
  surfaces, checked for contrast but not yet designed.
* The kit's builders cover the kit's own vocabulary; anything else is a stock
  iced widget typed with `iced_luminate::Theme`.
* Known issues of the whole workspace are listed in the repository's
  [docs/known-issues.md](https://github.com/sonata-ltd/luminate/blob/master/docs/known-issues.md).

## Related crates

* [`iced_animate`](https://crates.io/crates/iced_animate),
  [`iced_texture_cache`](https://crates.io/crates/iced_texture_cache),
  [`iced_page_router`](https://crates.io/crates/iced_page_router) are the
  underlying crates. Each works on its own.

Example: `cargo run -p iced_luminate --example overview --features tokio` (no
environment variables). It lives in the
[repository](https://github.com/sonata-ltd/luminate/tree/master/luminate/examples)
and is not part of the published crate. Changes are listed in the workspace
[CHANGELOG](https://github.com/sonata-ltd/luminate/blob/master/CHANGELOG.md).
