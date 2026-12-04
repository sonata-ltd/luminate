# `iced_luminate`

The Luminate design kit for [iced](https://iced.rs) 0.14. It provides a theme,
descriptors that `Luminate` turns into elements, and supporting widgets.
It re-exports `iced_animate`, `iced_texture_cache`, and `iced_page_router`, so
an application needs one dependency line.

## Minimal example

```rust,no_run
use iced_luminate::descriptor::Button;
use iced_luminate::iced::widget::column;
use iced_luminate::iced::{self, Task};
use iced_luminate::theme::typography::FONT;
use iced_luminate::{Element, Luminate, Theme};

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
it. `button`, `input`, `sidebar`, `header`, `card`, and `pager` turn descriptors
into `Element`s; `theme()` and `motion()` expose the parts, so a page animates
its own values against `luminate.motion()`.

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

`descriptor::Button`, `Input`, `Sidebar`, `Header`, `Card` and `Pager` are plain data
with public fields and builder methods: `Button::new("Save").hierarchy(
ButtonHierarchy::Secondary).on_press(msg)`, `Input::new(placeholder,
value).label("Name").error(Some("required")).on_input(msg)`,
`Sidebar::new(items).axis(Axis::Vertical).collapsed(false)`,
`Header::new(items).shadow_side(ShadowSide::Trailing)`,
`Card::new("Title").pages(steps, current).controls(row)`,
`Pager::new(pages).current(i)`.

Button labels are centered by default. Use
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

### Router

`iced_luminate::router` is `iced_page_router`; `iced_luminate::Router` is
`Router<Luminate, Theme, Renderer>`, i.e. pages receive the `Luminate` as their
context. `iced_luminate::texture` is `iced_texture_cache`, and `Cached`, `Pager`
and `TextureCache` are re-exported at the root.

### Widgets

`widget::multi_border::MultiBorder` (`multi_border(..)`),
`widget::sidebar::Sidebar` (`sidebar(..)`), `widget::header::Header`
(`header(..)`) and `widget::error_bubble::ErrorBubble` (`error_bubble(..)`) are ordinary iced widgets with
`Catalog`s for both `iced::Theme` and `theme::Theme`; the descriptors above are
the usual way in. Sidebar and Header share their implementation in
`widget::collapsible_bar`; the former has an inner trailing-edge shade, while
the latter has an external edge-directed shadow.

`iced_luminate::widget` is also the namespace to build views from: iced's
widget names, with Luminate's own `column`, `row`, `grid`, `keyed::column`,
`container`, `button`, `scrollable` and `stack` (and `column!`, `row!`,
`stack!`), which report how they draw so that a layer around them can skip
what is out of view; every other iced widget is re-exported by name.
Layers and compositing live in `widget::compositing`.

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

Styles are iced's types (`widget::button::Style`, `widget::container::Catalog`,
…), so closures and themes carry over. Differences: the scrollable's
`Direction`, `Scrollbar`, `Anchor` and `Viewport` are Luminate's own types
(`Scrollbar` is built with `with_width(..)`, `with_margin(..)`, … and read
with `width()`, …; `Anchor` converts to and from iced's); `progress_bar` and
`table` are Luminate's widgets; the containers need a renderer implementing
`iced_texture_cache::TextureRenderer` (Luminate's `Renderer` does).
Widgets built elsewhere through `iced::widget` keep working inside layers,
which then draw their content in full. A layer culls only when told its
content is trusted: `layer(content).culled_discovery(true)`.

## Feature flags

| Feature | Default | Effect |
|---|---|---|
| `bundled-font` | yes | Embeds Inter and enables `Luminate::load_fonts()`. |
| `wgpu`, `tiny-skia` | yes | Backends, passed to `iced` and `iced_texture_cache`. |
| `crisp`, `thread-pool`, `linux-theme-detection`, `x11`, `wayland` | yes | iced's own defaults, passed through. |
| `svg` | always on | The kit draws icons with `svg`. |
| `image`, `canvas`, `hot`, `strict-assertions` | no | Passed to `iced` (and `iced_texture_cache` where it applies). |

Colour is gamma-correct: there is no `web-colors` feature, and iced's
`web-colors` (one of iced's own defaults) must stay off. wgpu blends in
linear light and iced's `tiny_skia` in encoded sRGB, each the same for flat
and 3D content (see `iced_texture_cache`'s README, "Colour and formats").
`iced_luminate` never enables `web-colors`. If the application also names
`iced` directly, that line must disable iced's defaults and re-list what it
needs; otherwise `web-colors` comes back through feature unification and
the build fails to compile with a message naming this fix:

```toml
[dependencies]
iced_luminate = { version = "0.1", default-features = false, features = ["bundled-font", "svg", "wgpu", "tiny-skia", "thread-pool", "x11", "wayland"] }
# Only if `iced` is a direct dependency as well:
iced = { version = "0.14", default-features = false, features = ["wgpu", "tiny-skia", "thread-pool", "x11", "wayland"] }
```

## Limitations

* The theme is a value, not a trait: custom looks are a modified `Theme`, not
  a new type. `Theme::DARK` is a first pass: the light metrics on dark
  surfaces, checked for contrast but not yet designed.
* Descriptors cover the kit's own vocabulary; anything else is a stock iced
  widget typed with `iced_luminate::Theme`.
* Rotation is not an animation tier (the compositor blits axis-aligned).

## Related crates

* [`iced_animate`](https://crates.io/crates/iced_animate),
  [`iced_texture_cache`](https://crates.io/crates/iced_texture_cache),
  [`iced_page_router`](https://crates.io/crates/iced_page_router) are the
  underlying crates. Each works on its own.

Example: `cargo run -p iced_luminate --example overview` (no environment
variables). It lives in the
[repository](https://github.com/sonata-ltd/luminate/tree/master/luminate/examples)
and is not part of the published crate. Changes are listed in the workspace
[CHANGELOG](https://github.com/sonata-ltd/luminate/blob/master/CHANGELOG.md).
