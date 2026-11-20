# `iced_texture_cache`

Texture caching for [iced](https://iced.rs) 0.14 without an iced fork. Wrap an
expensive subtree in
`Cached`: it is rasterized once into a texture and composited as a single
textured quad on every following frame, optionally translated, scaled,
rotated, skewed or faded by an animated value from `iced_animate`. That is the *compositor tier*
of the animation engine. Moving the image does not run layout or record the
subtree again.

## Minimal example

```rust,no_run
use iced::widget::{column, text};
use iced::Vector;
use iced_texture_cache::iced_animate::{curves::SMOOTH, key, Motion};
use iced_texture_cache::{cached, Element, TextureCache};

struct App {
    motion: Motion,
    // The handle *is* the texture's identity: keep it in state.
    cache: TextureCache,
    open: bool,
}

#[derive(Debug, Clone)]
enum Message {
    Toggle,
}

impl App {
    fn new() -> Self {
        Self {
            motion: Motion::new(),
            cache: TextureCache::new(),
            open: false,
        }
    }

    fn update(&mut self, message: Message) {
        match message {
            Message::Toggle => self.open = !self.open,
        }
    }

    fn view(&self) -> Element<'_, Message> {
        let offset = self.motion.to(
            key!(),
            SMOOTH,
            if self.open { Vector::new(240.0, 0.0) } else { Vector::ZERO },
        );

        self.motion
            .host(column![cached(self.cache.clone(), text("expensive")).translate(offset)])
            .into()
    }
}

fn main() -> iced::Result {
    iced::application(App::new, App::update, App::view).run()
}
```

Add to `Cargo.toml`:

```toml
[dependencies]
iced = "0.14"
iced_texture_cache = "0.1"
```

`Element` is `iced::Element<'_, Message, Theme, iced_texture_cache::Renderer>`;
every stock iced widget is generic over the renderer, so nothing else in an
application changes. `iced_animate` is re-exported as
`iced_texture_cache::iced_animate` so the versions always match.

## Concepts

### Recording and compositing

`Cached` records its content when the cache is new or invalidated, or when the
content's size, the window's scale factor or the supersample factor changes.
Every other frame it composites the texture under the effective transform.
`translate`, `scale` and `opacity` take `Anim` values from the engine and bind
them at `Tier::Composite`; `supersample(f)` records at `f` times the device
resolution for content that will be enlarged.

### Invalidation

Invalidation is automatic when the content reacts to an event (captures it,
publishes a message, invalidates layout or widgets, requests a redraw, or
changes its hover appearance). Call `TextureCache::invalidate` for content
that changes without an event; `auto_invalidate(false)` makes that the only
event-driven trigger (size and scale changes and nested caches still
re-record). `TextureCache::generation()` counts invalidations. A nested
`Cached` is baked into its outer's texture, and an inner re-record forces the
outer to re-record in the same frame.

### Crispness

`pixel_snap(PixelSnap::Auto | Always | Never | LayoutOnly)` controls whether
the composited texel grid is snapped to the device-pixel grid. `Auto` (default)
snaps a pure translation once it is at rest, so the resting frame is
pixel-exact while motion stays smooth; it never snaps while a live scale is
bound. `LayoutOnly` snaps only the layout origin. `supersample_in_motion(true)`
records at ≥ 1.5× while moving and drops back at rest (one extra record per
rest↔motion transition).

### Transforms

`Cached::transform` takes a CSS transform list (`iced_animate::transform`,
re-exported here as `transform`): `translate`, `rotate`, `scale` (negative
and non-uniform too), `skew`, `skew_x`, `skew_y` and `matrix`, applied in
order about `Cached::transform_origin` (the centre by default). The map
composited is CSS's, with `translate` and `scale` standing in for the CSS
properties of those names: `translate · T(origin) · scale · list ·
T(−origin)`. Percentages (`Offset::with_fraction`) refer to the layout box
and are resolved as it is laid out, so `translate(-50%)` keeps working while
the box changes size.

```rust
use iced::Degrees;
use iced_texture_cache::transform::{Offset, TransformList};

let tilt = TransformList::new()
    .translate(Offset::with_fraction(-0.5), 0.0)
    .rotate(Degrees(12.0))
    .skew_x(Degrees(-6.0));
assert_eq!(tilt.len(), 3);
```

3D functions work too — `perspective`, `rotate_x`, `rotate_y`,
`rotate_3d`, `translate_z`, `scale_3d`, `matrix_3d` — with
`TransformOrigin::z` for the origin's depth. The box's plane is drawn flat
into the space it is laid out in, as CSS draws a 3D-transformed element
outside a 3D rendering context: both backends sample it
perspective-correctly per pixel, cut away whatever passes behind the eye,
and ramp its edges across one device pixel measured where they are drawn. A
turn without perspective (`rotateX` alone) draws through the 2D path.

```rust
use iced::Degrees;
use iced_texture_cache::transform::TransformList;

let card = TransformList::new().perspective(600.0).rotate_y(Degrees(35.0));
assert!(!card.is_2d());
```

Animate a list with `Motion::transform(key, curve, list)`, which
interpolates the CSS way — matching functions one by one, the rest by matrix
decomposition, 2D or 3D — against the layout box, which this widget
supplies. The texture is recorded upright and resampled under the
whole map every frame, so animating a transform never re-records or
relays out (`Tier::Composite`). Both backends resample through the same
`FilterQuality` kernel and anti-alias the rotated quad's edges and its
rounded corners across one device pixel.

The pointer follows the picture: the cursor handed to the content is mapped
through the inverse, so a rotated button is pressed where it is drawn. A
host that hit-tests without rendering through this crate can ask the same
maps directly — `TransformList::to_matrix`, `Matrix3d::around`,
`Transform::to_local` and `Transform::hits` (through perspective) are plain
arithmetic in `iced_animate`. Nested transformed caches compose: the inner one is baked,
turned, into the outer texture, and the pointer is mapped back through both.

A transform that collapses the content (`scale(0)`, a 90° skew) draws
nothing and is not hit, as in CSS. Under a rotation or a skew `Snap` has no
grid to land on and composites with one bilinear tap; `live_at_rest` draws
live only while the map is a translation and a positive uniform scale, which
is all iced's own transformations can express.

### Reconstruction filter

A texture composited between device pixels has to be resampled, and
`FilterQuality` picks the kernel that does it:

| Tier | Cost | Look |
|---|---|---|
| `CatmullRom` | up to 9 hardware-bilinear taps, 3 for an axis-aligned slide, 1 at integer phase | sharpest; keeps moving text and edges crisp |
| `Bilinear` | one tap | glides smoothly, slightly soft while moving |
| `Snap` | one tap on the pixel grid | always crisp, motion steps by whole device pixels |

`Snap` **overrides `pixel_snap`**: its crispness comes from the geometry, not
from the shader, so it snaps whatever that policy asks for.

Without a choice the tier follows the graphics adapter — `CatmullRom` on a
discrete GPU, `Bilinear` on an integrated one, `Snap` on anything else
(software, virtual, unknown), where a fragment-heavy kernel would hurt most.
The software backend has no adapter and composites `Bilinear` by default.
Both backends run the same kernels: the software backend resamples each
composite on the CPU (`resample.rs`) with the arithmetic of the wgpu shader —
the same Catmull-Rom weights, the same integer-phase shortcuts, the same
clamping — so `CatmullRom` is as sharp there as on a GPU, at the cost of up
to sixteen texel reads per pixel while the composite moves.

`set_filter_quality(quality)` forces one tier for the whole process (call it
before `run()`; `set_filter_quality(None)` restores the automatic choice), and
`Cached::filter_quality` / `Pager::filter_quality` override it per widget. The
tier only affects compositing, so changing it never re-records a texture.

Two caveats, both sharpened versions of the mipmap limitation below: with
`supersample` above 1 the texel grid is finer than the device grid, so the
integer-phase fast path never fires and the full kernel runs on a minification
it cannot fix; and at a `scale` well below 1 `CatmullRom`'s high-frequency
boost makes the aliasing slightly more visible than `Bilinear` does.

### Warping

`Cached::genie` applies a non-affine collapse that `scale` cannot express.
`Warp::Genie` draws the content into one of its own corners the way a window
minimises into a dock icon. Its shape is taken from `KWin`'s magic lamp effects
and `GenieWarpMesh`, which warps a real window against the real effect: the
content travels along its axis toward the anchor, and an S-curved side
profile argued by each row's position *along that travel path* draws the rows
into a neck one after another, so the near edge necks down while the far edge
still holds its width. The rows converge on a band of the width you give it,
not on a point, and each row's travel is lagged by its distance from the
anchor — `stretch_power`, which keeps the wide end of the shape on screen
instead of letting it leave as fast as the narrow end. `curve_in` and
`curve_out` are the side curve's own control values, bending it sooner at the
wide end or later at the neck; their defaults are the reference's curve. The stretch and the travel overlap heavily, which is what
stops it reading as two animations. What passes beyond the anchor is consumed
by it.

It is evaluated per destination pixel in the fragment shader as an inverse
map, so it costs no mesh, no extra draw call and no re-record — it binds at
`Tier::Composite` like `translate`, `scale` and `opacity`.

The map only ever shrinks the image inside its own rectangle, so nothing has
to make room for it and no sibling moves. That holds because progress is
clamped to `0..=1`; drive it with a curve that does not overshoot, such as
`curves::QUICK` or `curves::SMOOTH`. A bouncy curve is not wrong so much as
wasted — it flattens against the clamp.

While a warp is live the composite drops to `FilterQuality::Bilinear`: the
neck is severe minification, a cache texture has no mip chain, and
`CatmullRom`'s high-frequency boost makes that worse. The configured tier
returns at rest.

`Cached::border_radius` rounds the collapsing shape as well. A rounded corner
recorded into the texture is pixels, and squeezing a row squeezes its corner
with it: 8 px at a `target_width` of 0.12 is drawn about 1 px wide and reads
as a straight cut. So while the genie runs the shader rounds each row in
screen space instead, at the radius you gave, clamped to half the visible
shape so a narrow end becomes a stadium. At rest the same radius cuts the
texture, so the handover is seamless in both directions.

The software backend has no shaders, so the genie degrades there to a scale
about the same anchor at the same progress: the motion and its timing
survive, the neck does not, and the rounded corners scale with the rest.

### Morphing

`Cached::morph` carries the content into another rectangle, the way iOS
closes an app's screen into its icon. At progress `1` the content is in its
own bounds; at `0` it is at `Morph::target`. In between, the frame it is
shown in is interpolated rectangle-wise — position, width and height apart,
so its proportions change on the way — and its corner radius runs from
`Morph::radius` to `Morph::target_radius`.

The content is never stretched. It is scaled uniformly by whatever makes it
cover the frame, centred on it, and the frame cuts away what overhangs. That
is a transform, a clip, and on wgpu the composite's rounded mask, which also
smooths the crop's straight edges; nothing is re-recorded or laid out again,
and it binds at `Tier::Composite`. While it runs the composite drops to
`FilterQuality::Bilinear`, as for a genie: the far end is heavy minification
of a texture with no mip chain.

Where the frame goes on the way is a `MorphPath`. `Morph` is the straight
one; implement the trait to choreograph your own transition — position,
size and corners each on their own schedule, along a curve — and the fitting
stays the same. `MorphFrame::cover(bounds, frame, radius)` is that fitting,
public, returning the frame, its radius, the scale and the crop. Use it for anything that has to
follow the content — a shadow drawn outside the texture, for instance, which
a crop would otherwise cut off on the first frame. Progress is clamped to
`0..=1`; drive it with a critically damped spring. On the software backend
every frame of the morph is resampled on the CPU, mask and all.

### Frosted glass

`frosted(source)` composites a **blurred copy of somebody else's cached
texture** as its own backdrop: the part of `source` that lies under the
pane's bounds on screen, not the source stretched across it. Each pixel of
the pane reads the point of the source drawn there, through the inverse of
the map the source was composited under, so a source turned, skewed or
mirrored by `Cached::transform` shows through the glass the way it is drawn.

```rust,ignore
stack![
    cached(page.clone(), expensive_page()),
    frosted(page).radius(12.0).opacity(fade),
]
```

`radius` is the sigma of the equivalent Gaussian in logical pixels. It is
stated that way, rather than as a number of passes, because the two
backends run different kernels — a separable Gaussian over a downscaled copy
on wgpu, three box passes on `tiny_skia` — and both calibrate to it.

The blur is computed **once per rasterisation of the source**, at a reduced
resolution (`downscale`, a power of two in `1..=8`, derived from the radius
by default). Moving the pane, resizing it, clipping it and fading it cost
no blur, only the composite (on `tiny_skia`, a resample of the pixels the
pane covers, kept while it rests); only changing content underneath, the
radius or the downscale re-blurs. Reconstruction is always bilinear, whatever
`set_filter_quality` says: sharpening what was deliberately blurred would
ring on flat gradients and cost nine taps instead of one.

`border_radius` rounds the pane. It is needed even when the content behind is
already rounded, because a blur spreads outwards: an opaque source under a
square pane bleeds past its own rounding with nothing to cut it back. Nothing
in iced does this for you — `iced_tiny_skia` never reads
`image::Image::border_radius`, and this crate's own composite draws an
unmasked quad — so `Cached::border_radius` exists for the same reason and does
the same thing for a plain cached texture. Changing it never re-records and
never re-blurs.

`frosted` only *reads*: it never records, so pointing any number of panes at
one handle does not break the one-handle-per-widget rule, which is about two
writers.

The source must be drawn **before** the pane — the natural order for glass
over content. Drawn the other way round the pane shows the previous frame's
texture and catches up on the next; that is documented behaviour, not a bug.
There is no backdrop blur of arbitrary screen content: iced gives a widget
no access to the framebuffer, so what is blurred is always a texture this
crate recorded.

The two backends' kernels only agree in colour space with `web-colors` on
(the crate default). With it off (gamma-correct linear colour) the
compositing surface is sRGB-typed, so the GPU's separable Gaussian sums
linearised light while the software backend keeps averaging the stored
sRGB bytes — the same colour-space split the Surface format section below
describes for ordinary compositing, here affecting the blur's own
arithmetic rather than just resampling. The two chains then compute
genuinely different pictures from the same `radius`: measured across a
black/white edge, the peak channel divergence is up to 73/255 and the
blurred profile's own second moment (its *effective* sigma) comes out 3.55
against a requested-and-delivered 3.00 in software — 18 % wider. Nothing
here converts between the two spaces; see `blur::gpu`'s "Colour space"
section for why and what would be needed to close the gap.

### Z-order

Anything drawn *after* a `Cached` inside the same parent layer renders
**beneath** the cached texture (iced's layer stack reopens the previous layer
after the texture's clip; the same happens for `image`/`text` vs quads). Put
overlapping siblings in a `stack`, which gives each child its own layer. The
`cache_benchmark` example shows both.

### Pager

`Pager::new(pages).current(i)` is a horizontal stack of pages that slides
between them. While sliding, each visible page is recorded into its own
texture and composited under the slide, and the height interpolates between
the pages. It uses `Tier::Layout` and the `STRUCTURAL` curve by default;
`.curve(..)` changes the curve. At rest, it draws the current page directly
and snaps it. `.motion(m)`
binds it to an engine; without one it switches instantly.

`pixel_snap` and `filter_quality` apply to the *sliding* frames only — the
resting page is drawn directly on the device grid under every policy.

The two axes of a slide are not alike. `x` carries the motion and must stay
fractional or the page steps by whole device pixels; `y` moves only because
the pager interpolates its height between the two pages and centres each one
in the result. Leaving `y` fractional is expensive: with both axes off the
grid the composite runs its full 9-tap kernel and resamples the page
*vertically*, which is the direction text can least afford to lose. `Auto`
(the default) therefore snaps `y` and leaves `x` alone — smooth horizontally,
crisp vertically. `LayoutOnly` additionally snaps the pager's own `x` origin,
keeping only the slide fractional, so the blur level cannot breathe when the
surrounding layout shifts mid-slide. `Always` snaps both axes; `Never` snaps
neither and is an escape hatch, not a good default.

### Renderer and compositor

`Renderer` and `Compositor` are iced's own wgpu / tiny-skia fallback types
over thin wrappers that add cache storage and a per-window scale factor; iced's
`application(..)` picks them up from the `Element` alias. Backend selection
follows iced (`ICED_BACKEND=wgpu|tiny-skia` forces one);
`TextureRenderer::backend` reports which one is active. `TextureRenderer` is
the open trait a custom renderer implements to be cacheable: `record` returns
`Record::{Fresh, Reused, Uncacheable}`, and on `Uncacheable` the widget draws
its content in place.

### Surface format

With iced's `web-colors` on, the compositor never picks a float swapchain
format: it prefers `Bgra8Unorm`/`Rgba8Unorm`, then any integer non-sRGB
format. Stock iced can land in `Rgba16Float` on NVIDIA + Wayland and encode
sRGB twice ("washed-out" greys). `RUST_LOG=info` prints the adapter's format
list and the choice once the application installs a `log` backend (the
examples use `env_logger`).

## Feature flags

| Feature | Default | Effect |
|---|---|---|
| `wgpu` | yes | The GPU backend (`iced_wgpu`); textures are GPU textures. |
| `tiny-skia` | yes | The software backend; caches are pixmaps, resampled on the CPU and composited through the image pipeline, so it enables `iced_tiny_skia/image` (the `image` decoder) even without `image`. |
| `crisp` | yes | iced's text crispness (`iced_core/crisp`). |
| `web-colors` | yes | iced's sRGB-in-non-sRGB colour handling; off = gamma-correct linear colour (disable it in your `iced` line too). |
| `x11`, `wayland` | yes | Linux window platforms for the software path; no effect elsewhere. |
| `image` | no | The `image` widget. |
| `svg` | no | The `svg` widget. |
| `canvas` | no | Geometry (`canvas`). |
| `strict-assertions` | no | wgpu validation and debugging flags. |

At least one of `wgpu`, `tiny-skia` must be on (`compile_error!` otherwise).
Disabling a backend really removes it from the build. `thread-pool` and
`linux-theme-detection` belong to your own `iced` dependency line.

To turn `web-colors` off (gamma-correct linear colour), disable the defaults
on **both** lines and re-list what you need; the two lines must agree, since
`iced` and this crate share one `iced_renderer`:

```toml
[dependencies]
iced = { version = "0.14", default-features = false, features = ["wgpu", "tiny-skia", "thread-pool", "x11", "wayland"] }
iced_texture_cache = { version = "0.1", default-features = false, features = ["wgpu", "tiny-skia", "x11", "wayland"] }
```

## Limitations

* Paint-tier engine tracks *inside* a cached subtree are not detected (the
  engine ticks outside it); put an animating `Cached` outermost, or its outer
  will re-record every frame.
* The texture covers the whole layout box, not the visible part: a `Cached`
  around a long list inside a `scrollable` records the entire list.
* Only the cursor is mapped through `translate`, `scale` and `transform`;
  positions carried by events reach the content untransformed, and overlays
  of scaled, rotated or skewed content open at the layout origin.
* The software backend resamples a composite on the CPU over the pixels it
  covers: once while it rests, once per frame while it moves.
* Content too large for a texture is drawn in place upright (same centre
  and area) under a rotation or a skew, with a warning.
* Order follows draw order and layers; there is no explicit z-index.
* The scale factor used for recording lags one frame behind a DPI change.
* Textures are bounded by the device limit (GPU) or 16 384 px and 256 MiB
  (software); oversize content draws inline with a warning, without group
  opacity.
* A record borrows a nested renderer from a pool that holds one per nesting
  depth (a `Cached` inside a `Cached` takes a second one), so nothing is kept
  per cache except its texture. Composites are sampled bilinearly without
  mipmaps:
  keep `supersample ≤ 2 × scale`.
* Native only; wasm is not supported.
* `frosted` blurs a texture this crate recorded, never the screen: there is
  no `backdrop-filter` over arbitrary content without forking the renderer.
* A pane drawn before its source shows the source's previous frame.
* With `web-colors` off, `frosted`'s two backends blur the same `radius` in
  different colour spaces (linear on wgpu, stored sRGB bytes on
  `tiny_skia`) and can diverge by up to 73/255 at a high-contrast edge; see
  "Frosted glass" above.

## Related crates

* [`iced_animate`](https://crates.io/crates/iced_animate): the engine
  (re-exported here).
* [`iced_page_router`](https://crates.io/crates/iced_page_router): pages and
  history.
* [`iced_luminate`](https://crates.io/crates/iced_luminate): a design kit built on
  all three.

Examples (`cargo run -p iced_texture_cache --example <name>` from a checkout;
they live in the
[repository](https://github.com/sonata-ltd/luminate/tree/master/texture_cache/examples)
and are not part of the published crate):

| Example | Shows | Environment |
|---|---|---|
| `compositor` | `translate`/`scale`/`opacity`, auto-invalidate, nesting | `ANIM_AUTOPLAY=1` flips every 1.5 s |
| `pager` | `Pager` | `ANIM_AUTOPLAY=1` advances every 1.5 s |
| `cache_benchmark` | a heavy scene cached vs direct, the z-order rule, all knobs in-UI | `BENCH_LOG=1` prints statistics to stderr |
| `transform` | `Cached::transform` driven by `Motion::transition`: rotation, skew, mirror, a mismatched list, and a turned button | `ANIM_AUTOPLAY=1` flips every 1.5 s |

Measurements are in
[BENCHMARKS.md](https://github.com/sonata-ltd/luminate/blob/master/texture_cache/BENCHMARKS.md);
changes in the workspace
[CHANGELOG](https://github.com/sonata-ltd/luminate/blob/master/CHANGELOG.md).

## Radial paint layers

`radial_gradient(Radial)` is a decorative leaf, composed with iced's `stack`.
It does not own content, intercept input, or require a `TextureCache`. The
GPU draws an analytic fill through iced's public custom primitive API; no SVG,
CPU rasterisation, intermediate texture or extra render pass is involved.
`RadialRenderer` is separate from `TextureRenderer`, so downstream renderer
wrappers delegate only the operations they support.

```no_run
use iced::{Color, widget::{container, stack, text}};
use iced_texture_cache::{Radial, radial_gradient};

let glow = Radial::new()
    .center([0.5, 0.9])
    .radii([0.8, 0.9])
    .add_stop(0.0, Color::from_rgba(0.03, 1.0, 0.03, 0.2))
    .add_stop(1.0, Color::TRANSPARENT);
let _: iced_texture_cache::Element<'_, ()> = stack![
    radial_gradient(glow).width(320).height(180).border_radius(20.0),
    container(text("Ready to play")).padding(24),
].into();
```

The centre and two radii use fractions of the widget's width and height, so
an ellipse resizes with its bounds. The centre may lie outside the bounds.
Up to eight stops are sorted; equal offsets replace the preceding colour.
Finite channels are clamped; invalid stops are ignored. Endpoints extend
outwards (pad). Zero stops, invalid geometry or non-positive opacity paints
nothing; one stop is a solid fill. Colours interpolate premultiplied in iced's
active colour space, avoiding dark fringes when fading to transparent black.
Only the fill is rounded: sibling content and overlays keep their own clipping.
Use a `container` around the stack for padding, borders and layout.

The widget's `center`, `radii` and `opacity` setters also accept live `Anim`
values. They are read at paint time and marked `Tier::Paint`. The normal
Luminate motion host drives them; there is no independent timer. Changes
invalidate enclosing cached recordings, including the final resting frame.
For a static fill, `cached(cache, stack![...])` works normally. For an animated
fill over static cached content, put `radial_gradient` beside `cached` in the
stack to avoid recording the content on each frame. To fade the whole group
without recording, use `cached(...).opacity(...)` on the outside.

On `tiny-skia`, the same fill is sampled on the CPU into one retained RGBA image
per widget. Geometry, colours, corners, raster scale or size changes regenerate
it; movement and opacity do not. A raster is limited to 16,384 pixels per side
and 16 Mi pixels total (64 MiB); larger fills log a warning and paint nothing.
Software image composition follows iced's raster backend and can differ from
GPU composition at fractional positions and in gamma-corrected alpha blending.

The Luminate `overview` example has a **Radial gradient** page with independent
centre/radius controls, transparency, corner masking, a cached comparison and a
button under a decorative overlay. Run `cargo run -p iced_luminate --example
overview --features canvas` from the workspace root.
