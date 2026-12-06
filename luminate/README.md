# `iced_luminate`

The Luminate design kit for [iced](https://iced.rs) 0.14. It provides a theme,
descriptors that `Luminate` turns into elements, and supporting widgets.
It re-exports `iced_animate`, `iced_texture_cache`, and `iced_page_router`, so
an application needs one dependency line.

## Minimal example

```rust,no_run
use iced_luminate::descriptor::Button;
use iced_luminate::iced::{self, Task};
use iced_luminate::theme::typography::FONT;
use iced_luminate::widget::column;
use iced_luminate::{Element, Luminate};

struct App {
    luminate: Luminate,
    clicks: u32,
    // Descriptors borrow their text, so the label lives in state.
    label: String,
}

#[derive(Debug, Clone)]
enum Message {
    Clicked,
}

impl App {
    fn new() -> (Self, Task<Message>) {
        let app = Self {
            luminate: Luminate::new(),
            clicks: 0,
            label: String::from("clicked 0"),
        };
        (app, Task::none())
    }

    fn update(&mut self, message: Message) -> Task<Message> {
        match message {
            Message::Clicked => {
                self.clicks += 1;
                self.label = format!("clicked {}", self.clicks);
            }
        }
        Task::none()
    }

    fn view(&self) -> Element<'_, Message> {
        // `host` wraps the root in the motion engine's clock.
        self.luminate.host(column![
            self.luminate.button(Button::new(&self.label).on_press(Message::Clicked)),
        ])
    }
}

fn main() -> iced::Result {
    // Before the application starts: text shaped earlier would not see them.
    Luminate::load_fonts();

    // iced's `application`, every window's view under its settling root.
    iced_luminate::application(App::new, App::update, App::view)
        // The kit's theme is the application's theme (`Theme` is `Copy`).
        .theme(|app: &App| *app.luminate.theme())
        .default_font(FONT)
        .run()
}
```

Add to `Cargo.toml`:

```toml
[dependencies]
iced_luminate = "0.1"
```

## Concepts

### `Luminate`

`Luminate::new()` (or `with_theme(Theme::DARK)`) holds a `Theme` and a `Motion`
engine. It is `Clone`, so pages can keep their own copy. `host(content)`
wraps the root of the view in the engine's clock. Nothing animates without
it. `button`, `input`, `sidebar`, `header`, `card`, `pager`, `progress_bar`,
and `tabs` turn descriptors into `Element`s; `theme()` and `motion()` expose
the parts, so a page animates its own values against `luminate.motion()`.

### Entry points and settling frames

`iced_luminate::application` and `iced_luminate::daemon` are iced's
`application` and `daemon` (they return iced's own builder) with every
window's view under its settling root (`animate::settle`): a frame that draws
something soft-edged as moving (a shape or a layer after a discrete move) gets
one more frame, which draws it at rest, and no more. A daemon's roots are keyed
by the window's `window::Id`. Started from `iced::application` instead, an
application puts `animate::settle::root` around its complete view itself (a
`host` wrapping the complete view is a root too); without one, a window draws
no settling frame, and the first ask is warned about. A root enables the
mechanism; it is complete only for what iced lets it observe: what iced 0.14
does not tell an application is listed in the repository's
`docs/known-issues.md`.

### Descriptors

`descriptor::Button`, `Input`, `Sidebar`, `Header`, `Card`, `Pager`,
`ProgressBar` and `Tabs` are plain data with public fields and builder
methods: `Button::new("Save").hierarchy(ButtonHierarchy::Secondary).on_press(msg)`,
`Input::new(placeholder, value).label("Name").error(Some("required")).on_input(msg)`,
`Sidebar::new(items).axis(Axis::Vertical).collapsed(false)`,
`Header::new(items).shadow_side(ShadowSide::Trailing)`,
`Card::new("Title").pages(steps, current).controls(row)`,
`Pager::new(pages).current(i)`.

Button labels are centred by default. Use
`Button::new("Save").width(220).align_x(iced::alignment::Horizontal::Left)`
to align the text to the left padding. With `.icon(handle)`, the label starts
immediately after the icon and its theme spacing.
The icon-to-label gap is configured per size through
`theme.button.small.icon_spacing`, `.medium.icon_spacing`, and `.large.icon_spacing`.

`Luminate::progress_bar(ProgressBar::new(0.0..=100.0, value))` follows iced's
range/value API, with `length`, `girth` and `vertical`. Use
`.indeterminate(true)` for the classic macOS animation, `.show_progress(true)`
for a percentage, and `.errored(true)` for the error variant. An error without
a percentage fills the track; with a percentage it keeps the current value.
Errors take precedence over indeterminate mode. Percentages use `styled_text`
in the wrapper; the low-level `widget::progress_bar` draws only the track.
`Theme::progress_bar` supplies geometry, typography and colours, derived from
the palette's accent and red 500. Indeterminate highlights run on iced's redraw
clock with a linear 2-second cycle and delays of 0, 1 and 2 seconds.

Add `.smoothed()` to animate changes in the filled fraction through Luminate's
shared `Motion` (keep the application root wrapped in `luminate.host(..)`).
The default is `animate::curves::QUICK`, a brisk 220 ms spring without bounce;
`.smoothing_curve(curve)` overrides it. The initial value appears immediately,
and new targets preserve spring velocity during a transition. Percentage text
shows the target value. Without `.smoothed()`, updates remain instant.

### Theme

`theme::Theme` is a value of every colour, metric and `TextStyle` the kit
draws with (`Theme::LIGHT`, `Theme::DARK`). It implements `iced::theme::Base`
and the `Catalog`s of the stock widgets (button, text input, container, text,
svg, scrollable, rule, checkbox, toggler, slider, radio, pick list, progress
bar, text editor, combo box) plus the kit's own widgets, so
`iced::application(..).theme(..)` hands one theme to everything and any stock
widget can sit inside an `iced_luminate::Element`, which is typed with it.
Customise it with struct update syntax, such as
`Theme { name: "Mine", ..Theme::LIGHT }`. Give each look a distinct `name`
so iced can detect theme changes. You can also derive a look from a palette
with `Theme::light` or `Theme::dark`.
`theme::palette` holds the colour scales, `theme::typography` the type scale.

### Fonts

The kit ships Inter (variable, upright and italic) under the SIL Open Font
License 1.1 (feature `bundled-font`, on by default). `Luminate::load_fonts()`
registers them with iced's text stack (call it before the application starts);
`typography::FONT` is the matching `iced::Font` for `default_font`. The licence
text is at
<https://github.com/sonata-ltd/luminate/blob/master/luminate/src/theme/typography/assets/OFL.txt>.
With `bundled-font` off, `FAMILY` still names the family and you provide the
files.

### Router and compositing

`iced_luminate::router` is `iced_page_router`; `iced_luminate::Router` is
`Router<Luminate, Theme, Renderer>`, i.e. pages receive the `Luminate` as their
context. `iced_luminate::texture` is `iced_texture_cache`, and the full
compositing vocabulary (`Layer`, `Frosted`, `Pager`, `ContentStack`, `Stack`,
`Publishing`, `GradientLayer`, `TextureCache`, `Backdrop`, `RootBackdrop`,
`NamedBackdrop`, CSS filters, 2D/3D transforms, CSS gradients, and
cross-window publication) lives under `iced_luminate::widget::compositing`
with widget type aliases defaulting to `iced_luminate::Theme` and
`iced_luminate::Renderer`.

### Widgets

`widget::multi_border::MultiBorder` (`multi_border(..)`),
`widget::sidebar::Sidebar` (`sidebar(..)`), `widget::header::Header`
(`header(..)`), `widget::error_bubble::ErrorBubble` (`error_bubble(..)`),
`widget::progress_bar`, `widget::table`, `widget::tabs`, `widget::dropdown`,
`widget::animated_text`, `widget::fading_scrollable`, and `widget::virtual_list`
are ordinary iced widgets with `Catalog`s for both `iced::Theme` and
`theme::Theme`; the descriptors above are the usual way in. Sidebar and Header
share their implementation in `widget::collapsible_bar`; the former has an
inner trailing-edge shade, while the latter has an external edge-directed
shadow.

`iced_luminate::widget` is also the namespace to build views from: `column`,
`row`, `grid`, `keyed::column`, `container`, `button`, and `scrollable` (plus
`column!` and `row!`) are stock `iced::widget::*` types with type aliases
defaulting to `iced_luminate::Theme` and `iced_luminate::Renderer` — every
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
aliases defaulting to Luminate's `Theme` and `Renderer`, so closures and themes
carry over directly. `stack` is `iced_texture_cache::Stack` (preserving
overflow for nested layers), and `progress_bar` and `table` are Luminate's
widgets. Stock `iced::widget::*` containers work natively inside layers with
culled discovery enabled: `layer(content).culled_discovery(true)`.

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
* Descriptors cover the kit's own vocabulary; anything else is a stock iced
  widget typed with `iced_luminate::Theme`.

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
