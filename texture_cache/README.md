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

Disable iced defaults to keep `web-colors` off for the gamma-correct cache
renderer. Add the following to `Cargo.toml`:

```toml
[dependencies]
iced = { version = "0.14", default-features = false, features = ["wgpu", "tiny-skia", "thread-pool", "x11", "wayland"] }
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
event-driven trigger (size and scale changes still re-record).
`TextureCache::generation()` counts invalidations.

### Layers and members

`Cached` is a `Layer` (`layer(content)` keeps its texture in the widget tree,
`.cache(TextureCache)` names one). A layer's texture holds its **own plane**:
the layers inside its content are its *members*, kept in a retained scene
with where each lies (the translations and clips of the content between),
and composited after it, directly, under its map composed with theirs —
turned, skewed or under perspective — clipped by polygons both backends
cover alike. Moving, turning, fading or warping a member re-records nothing;
a member's content change re-records only the member. Only group opacity,
rounded corners, warps and morphs of a layer with members, and panes of
glass reading it, composite a layer and its members into one surface. A
member drawn live (`live_at_rest`) keeps its content as a display list.
Content too large for one texture is recorded in tiles of what is visible,
through its own drawing — coarser levels of detail where it is far or
minified, so any visible region fits a fixed budget — and stays one layer:
transformed, clipped, ordered, hit-tested, faded, warped and placed in 3D as
a whole, its group surface in tiles too, drawn exactly as the layer in one
texture would be. A pager's
or content stack's pages are layers too, so layers inside a page stay
members.

### 3D rendering contexts

`perspective(distance)` and `perspective_origin` set the perspective a
layer's members are seen through. `transform_style(TransformStyle::Preserve3d)`
keeps the members in 3D. Within their shared context, the layer's own plane
and its members blend back to front wherever their projected footprints
overlap. Each plane supplies one colour per device pixel. The pixel weights
each blend by the area it covers, including where two planes cross.
When many curved edges, straight edges or depth crossings share a pixel,
tiny-skia and wgpu estimate its region areas using the same 1,024 visibility
samples.
`backface_visibility(Hidden)` drops a plane whose back faces the viewer. At
the pointer position, hit testing selects the front-most eligible plane
whose clipped footprint contains that point. Coplanar ties follow painting
order, and filter overflow is outside the hit box. As in CSS, opacity below
one, corners, a warp or a morph flatten the members into the layer’s plane. The `transform3d`
example shows two crossing cards.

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

`radius` is the standard deviation of a true Gaussian in logical pixels —
CSS's `blur()` — on the kernel both backends share (`iced_animate::filter`),
and `filter(list)` runs a CSS filter chain after it (`backdrop-filter`'s
functions, over the named source). A settled pane reuses its filtered
source snapshot. For a plain blur over a window-anchored source drawn
directly in the window, the renderer can keep the whole blurred source and
its spill. Moving or resizing the pane within that area, or fading it,
costs only the composite. Partitioned sources, derivatives beyond the
retention budget, recordings, additional filter functions and mapped or
cropped reads can instead filter the area the pane needs. Changing that
area can run the filter again. A new published source version or a new
radius also requires filtering. Reconstruction is always bilinear, whatever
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
writers. It reads the source's immutable frame-boundary snapshot, as
`Backdrop::of(source)` does; draw order within the reader's frame does not
select a mutable current-frame texture. Before that renderer has completed a
publishable source frame, the pane's backdrop is defined transparent and its
content still draws. A changed source version is adopted at the next frame
boundary.

Snapshots belong to the renderer/store that drew them. A cache drawn by two
windows has one version per renderer. To read a source drawn by another
window, wrap that window's root in `publishing(publisher, content)` and give
the pane the same identity with `.with_publisher(publisher)` plus an explicit
`.with_mapping(..)`. Windows of one luminate compositor share its publication
domain. Independently constructed compositors share a `PublicationScope` and
must include `scope.wakes()` (or its long-lived `wake_task`) in the
application so completed transfers redraw idle readers. Until a publisher is
available, or before its first complete version, the backdrop is transparent;
an ambiguous/unclaimed publisher never binds by draw order.
There is no backdrop blur of arbitrary screen content: iced gives a widget
no access to the framebuffer, so what is blurred is always a texture this
crate recorded.

Both backends filter the stored, encoded values (Filter Effects 1's sRGB),
in either build, so they draw the same picture from the same radius.

### Filters and backdrop filters

`Layer::filter` is CSS `filter`: a chain of `blur`, `brightness`,
`contrast`, `grayscale`, `hue-rotate`, `invert`, `opacity`, `saturate`,
`sepia` and `drop-shadow` (`iced_animate::filter`), applied to the layer and
its members as one group, in the layer's own space, after its rounded
corners and before its opacity and transform:

```rust,ignore
use iced_animate::filter::{DropShadow, Filter, FilterList};
use iced_animate::values::Length;

layer(card())
    .border_radius(12.0)
    .filter(FilterList::new([
        Filter::DropShadow(
            DropShadow::new(Vector::new(0.0, 6.0), Color::from_rgba(0.0, 0.0, 0.0, 0.4))
                .with_blur(Length::px(8.0)),
        ),
        Filter::Saturate(1.4),
    ]))
```

`Layer::backdrop_filter` is CSS `backdrop-filter`: what is painted behind
the layer, from its nearest backdrop root (a layer with opacity below one,
a filter, a backdrop filter, a warp or a morph; otherwise the outermost
layer), filtered with mirrored edges at its border box, cut by its corners
and drawn under its content. `Layer::backdrop(Backdrop::root().with_edge(
BackdropEdge::Surrounding))` reads past the box instead, and
`Backdrop::of(source)` reads a named source as `frosted` does. In a 3D
rendering context each piece of the plane reads what is painted before that
piece in the context's depth order.

Both are animatable (`Motion::filter`): lists interpolate function by
function where they correspond, and switch on the discrete timeline where
they do not.

Both backends run the same arithmetic: one Gaussian kernel computed in
`f64` (a true Gaussian, reduced for wide blurs within a measured bound,
any σ), `f32` intermediates (`Rgba32Float` on wgpu), one rounding at the
end. A filtered picture is filtered at full resolution and reduced for a
minified composite; past one texture it is filtered in chunks with no
seam. See `docs/design/filter.md`.

A third-party `TextureRenderer` implements `filter_texture` (the job is
`iced_texture_cache::effect::FilterJob`; `Plan::run` is the reference
executor) and honours `ContextPlane::piece` in `draw_context`.

### Z-order

A member layer is drawn over its parent's whole plane. Anything else drawn
*after* a `Cached` inside the same parent layer renders **beneath** the
cached texture (iced's layer stack reopens the previous layer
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
the open trait for custom texture operations and reporting containers. Generic
code that draws a `Layer`, `Frosted`, `ContentStack`, or `Pager` needs
`SnapshotRenderer`. The wgpu, tiny-skia, and fallback renderers implement
this sealed capability, which retains immutable pixels across frame boundaries,
recordings, and window transfers.

A custom renderer can keep its own command type in a display list.
`capture` returns `DisplayList::from_payload(commands)` for a complete
recording and `DisplayList::unreplayable()` if any operation could not be
retained. In `replay`, `list.payload::<MyCommands>()` borrows a complete
recording of that type. If it returns `None`, return `false` before drawing.
Use a private payload type for each incompatible command format.

`TextureRenderer::record` returns
`Record::{Fresh, Reused, Uncacheable}`; `fits` tells a widget beforehand
whether a texture of a size is allowed, and a layer records content too
large for one in tiles. A renderer used with `iced_animate::widget::Sized`
also implements `iced_animate::DeviceGrid`; returning `None` keeps the stock
`set_scale_factor` fallback, while this crate's renderers report their own
window's adopted scale. For exact bounded filters, `fits` must accept at
least 5×5 pixels: one output texel plus the mandatory two-texel
reconstruction gutter on each side.

### Colour and formats

Colour is gamma-correct: iced hands linear colours to wgpu, which blends
them in linear light. iced's own `tiny_skia` backend (stock iced 0.14) hands
the same colours to tiny-skia sRGB-encoded, which blends the encoded
values. Each backend keeps ONE blending space for everything it draws,
flat and 3D alike (D62): linear light on wgpu, encoded sRGB on tiny-skia.
Exactness is within each backend; the two differ for translucent colour by
design. Equal opacity does not make them equal either: rasterisation,
sampling and colour conversion are each backend's own.

This crate has no `web-colors` feature, and **the application must turn
iced's `web-colors` off in its own `iced` dependency line** (it is one of
iced's default features; see "Feature flags" below). With `web-colors` on,
iced writes sRGB-encoded values that the cache textures would encode a
second time; such a build fails to compile, with a message naming the fix.

The compositor selects an sRGB surface when available. If the adapter
offers both BGRA and RGBA sRGB with the same sample counts and supports
copies in both directions on the surface, the compositor prefers RGBA.
It can then draw the canonical frame directly into the window, saving an
offscreen texture and a full-window conversion pass. Otherwise the
adapter's first usable sRGB format takes priority, falling back to the
first usable format with a warning.

Every wgpu cache uses `CACHE_FORMAT` (`Rgba8UnormSrgb`). The window and
cache share an `iced_wgpu` engine when their drawing formats and sample
counts match. `RUST_LOG=info` prints the adapter's formats and the selected
surface format once the application installs a `log` backend.

### Headless GPU renderers in tests

Some drivers refuse a device once too many exist at once, or once video
memory runs short, counted over every process: the NVIDIA driver of an RTX
3050 laptop GPU (4 GiB, 615.78.08) reports "Parent device is lost" past 64
headless renderers in one process, past about 103 across processes, and
with as few as nine while another program held 3.2 GiB of its memory.
Set `LUMINATE_GPU_PERMITS=on` for GPU test runs. Each participating
headless `wgpu` renderer (what `iced_test` builds, and what
`Headless::new` returns, downstream crates' tests included)
first takes its share of a budget shared by processes using the same pool,
and keeps it until its device is gone: a device slot, and units of video
memory for what the device is expected to use. Each is an exclusive
`flock` on a lock file in `$XDG_RUNTIME_DIR/luminate-gpu-permits`
(with `~/.cache/luminate-gpu-permits` as the fallback when the runtime
directory is unset, or `LUMINATE_GPU_PERMIT_DIR` as an override); the kernel releases them when
their process exits, killed or crashed included. Two test binaries run
side by side (the ignored GPU suite and a differential sweep, say) thus
wait for each other instead of failing. Windowed renderers (the
compositor's) take no share.

By default, headless construction skips the budget and its lock files.
`LUMINATE_GPU_PERMITS` accepts `on` for 48 device slots, a positive slot
count, or `off` to disable it. Set
`LUMINATE_GPU_VRAM_MIB` to limit the memory (default 3 072 MiB, in units of 32; `off`
counts devices only). A device is expected to use 32 MiB
(`LUMINATE_GPU_DEVICE_MIB`); a test whose renderer draws large textures
builds it inside `testing::gpu_permit::with_device_mib(mib, ..)`, or a test
file's renderer helper inside `testing::gpu_permit::weighted(table,
default, ..)`, `table` giving MiB by test name (this crate's heavy tests
were measured: up to 2.6 GiB for one renderer). The budget
cannot see what other programs use: lower `LUMINATE_GPU_VRAM_MIB` on a GPU
that is busy otherwise. Processes sharing the directory should agree on the
numbers. `LUMINATE_GPU_PERMIT_TIMEOUT` (seconds, default 1 800) bounds a
wait: a test that holds a renderer while it builds another can wait for
itself once the budget is spent. If acquisition fails, headless construction
logs the cause and returns `None`. The explicit test helper `acquire` panics.
`LUMINATE_GPU_PERMIT_LOG` names a file each acquisition and release is
appended to. A test that requests its own `wgpu` device holds
`testing::gpu_permit::acquire()` (or `acquire_mib`) until the device has
dropped.

## Feature flags

| Feature | Default | Effect |
|---|---|---|
| `wgpu` | yes | The GPU backend (`iced_wgpu`); textures are GPU textures. |
| `tiny-skia` | yes | The software backend; caches are pixmaps, resampled on the CPU and composited through the image pipeline, so it enables `iced_tiny_skia/image` (the `image` decoder) even without `image`. |
| `crisp` | yes | iced's text crispness (`iced_core/crisp`). |
| `x11`, `wayland` | yes | Linux window platforms for the software path; no effect elsewhere. |
| `image` | no | The `image` widget. |
| `svg` | no | The `svg` widget. |
| `canvas` | no | Geometry (`canvas`). |
| `strict-assertions` | no | wgpu validation and debugging flags. |

At least one of `wgpu`, `tiny-skia` must be on (`compile_error!` otherwise).
Disabling a backend really removes it from the build. `thread-pool` and
`linux-theme-detection` belong to your own `iced` dependency line.

There is no `web-colors` feature: colour is gamma-correct (see "Colour and
formats"). iced enables `web-colors` by default, so an
application's own `iced` line must disable iced's defaults and re-list what
it needs; `iced` and this crate share one `iced_renderer`:

```toml
[dependencies]
iced = { version = "0.14", default-features = false, features = ["wgpu", "tiny-skia", "thread-pool", "x11", "wayland"] }
iced_texture_cache = { version = "0.1", default-features = false, features = ["wgpu", "tiny-skia", "x11", "wayland"] }
```

## Limitations

* Paint-tier engine tracks *inside* a cached subtree are not detected (the
  engine ticks outside it); put the animation on a `Layer` around the
  animating content.
* Composited through its surface, a layer's members are cut to its padded
  box.
* Content holding a text editor or canvas geometry cannot be kept as a
  display list (iced hands those over without a way to copy them): such a
  layer is not drawn live as a member; it records a texture, or tiles.
* Content too large for one texture is recorded in tiles of 1024 texels
  around its visible part, at most 64 per layer (and as many for its group
  surface), at coarser levels of detail (each half the last, up to 14: one
  tile over the largest grid) where the budget or the minification calls
  for it. Levels 1 to 4 are built from the content drawn at full
  resolution, halved by area averages in linear light; a coarser level `L`
  from the content drawn at level `L − 2`, so each of its texels averages
  16. The reductions are kept (64 MiB per layer): a coarse tile costs at
  most 324 area draws the first time (`4^L` up to level 4, its gutter
  reaching into its neighbours', 36 past it), nothing when it is shown
  again, and only the areas a `TextureCache::invalidate_region` overlaps
  when the content changes. Finding a frame's tiles looks at a bounded
  number of cells whatever the layer's extent (`testing::tile_work`).
  iced's `text_editor` and `canvas` ignore the viewport, so each draw
  costs their whole draw.
* The grid a layer's tiles are addressed on has at most 2²⁴ (16 777 216)
  texels a side, the last integer `f32` counts exactly. The cap applies to
  what is addressed, not to what is shown: a layer longer than that at its
  scale (16.7 million pixels at scale 1, 5.6 million at 3), and a group
  whose members lie farther out, is tiled over the window of its grid
  around what is in view, in blocks of 2²⁰ texels, at its own resolution,
  so content far from the view never lowers the resolution of what is in
  it (`tests/far_content.rs`). The window is coarser only where what is
  shown has no finer detail to give: where `f32` cannot place a texel of
  it (its spacing at the window wider than a texel, layout itself being no
  finer), or when what is in view is itself longer than the grid (seen
  from so far that its texels are far finer than the device's pixels).
  When the view leaves its window, the window moves and the layer's tiles
  are recorded again. Nothing panics or overflows at any finite extent.
  Positions are `f32`, iced's own: past 2¹⁶ texels from its origin a tile
  is composited from its own corner (its map composed in `f64`), so a
  far tile is placed as exactly as a near one, on both backends; the
  content's own layout still rounds to `f32` there (a coordinate of 10¹²
  is a multiple of 131 072). A layer recorded coarser than its view
  magnifies its texels, and where iced's two backends rasterise an edge
  differently (two quads meeting at a fraction of a pixel: tiny-skia
  lets the background through, wgpu does not) the magnified texel shows
  it; away from such edges the backends agree within 2/255
  (`tests/extremes.rs`). A layer under a uniform scale below `1e-4`
  (a determinant below `1e-8`) is collapsed and hidden, as before.
* After `invalidate()` of a tiled layer, whether a redrawn area changed is
  decided on the GPU on wgpu (a 128-bit hash, not cryptographic: a change
  goes unseen with probability about 2⁻¹²⁸), so the coarse tiles over
  every redrawn area are re-assembled and a group surface above them
  re-records once that frame; the software backend skips both.
* A region invalidated inside nested layers reaches each one as the bounds
  of the region carried through the maps, grown at each resampling step by
  three texels of the coarsest level shown there (see the design note);
  past a warp or a map that is not invertible, the layers further out are
  invalidated whole. A member that changes without a region re-records its
  whole footprint (a conservative bound: under a warp or in a 3D context,
  the whole group surface).
* Members are not clipped by their parent's bounds (overflow is visible);
  only explicit clips clip them.
  A group's surface and a flattened plane grow to hold overflowing
  members; a group in tiles, or one too large for one texture with its
  overflow, draws its surface in tiles over the grown extent. Inside a layer's
  content, every clip the content opens cuts its members — including the
  layers a stock `iced::widget::Stack` opens over its viewport. Use
  `iced_texture_cache::stack` (or `iced_luminate::stack`), whose layers
  only stack, for members to overflow its viewport. iced's `float` needs
  no replacement: it opens a layer only when floating, in its overlay,
  which is drawn outside any layer's content (`float.rs:322`), so it never
  cuts a layer's members.
* A layer finds its members by drawing its content (`Widget::operate` can
  find a member but cannot draw it). Drawn live, in tiles, or reached for a
  stale member, a layer whose content *reports how it draws* draws it only
  for what is in view and the way to each member whose transformed
  footprint is in view; otherwise it draws all of it. Luminate's
  containers report: `column`, `row`, `grid`, `keyed::column`,
  `container`, `button`, `scrollable` and `stack` from this crate (also in
  `iced_luminate`), with iced's API and style types. iced's own containers
  work too, at the cost of a full traversal each time a layer finds its
  members. Their styles are iced's own types, so an existing theme styles
  them without adapters; the scrollable's `Direction`, `Scrollbar`,
  `Anchor` and `Viewport` are its own (iced's keep their fields private),
  with iced's semantics (a `Scrollbar` read through `width()` and built
  through `with_width(..)`), and it answers iced's scroll
  operations by `Id`. A custom container opts in through `report::DrawReporting` and
  `report::operate`, or wraps its content in `report::reported`; a culled
  pass is checked as it runs and falls back to a full one when anything
  unreported shows up. Discovery is redone when the content's layout,
  structure, a scroll offset or a report's `generation` changes, and when a
  member comes into view; a member laid out far from where its transform
  shows it can make that cost a full traversal's. Culling is opt-in per
  layer, `Layer::culled_discovery(true)`: a widget can forward its tree,
  layout, `operate` and drawing to its content and so be invisible to
  every check, so the layer must be told its content holds no such widget
  whose drawing depends on the viewport. Without it the layer traverses in
  full. A culled pass found unsound is discarded, pixels included.

  ```rust
  use iced_texture_cache::{column, layer, scrollable};

  // Forty rows in a live layer in a scrollable, its content trusted: the
  // first frame draws the rows in view, not all forty.
  let rows = column((0..40).map(|i| iced::widget::text(i).height(50).into()));
  let list = layer(rows).live_at_rest(true).culled_discovery(true);
  let _: iced_texture_cache::Element<'_, ()> = layer(scrollable(list).height(100)).into();
  ```
* Clips between a layer and its members have no fixed complexity limit:
  any nest of turned clips intersects to the polygon it is, rendered
  consistently across the supported backends within available resources
  and numerical precision (on wgpu, a frame's clip edges are held in a
  storage buffer, or a float texture where there are no storage buffers,
  that grows as needed and splits into further stores past the device's
  limits).
* The renderer hands the backend no empty layer: a layer reaches it when
  something is drawn inside (an empty one would draw nothing). On
  `iced_wgpu` 0.14 an empty layer can give the layers merged after it its
  own bounds, cutting or dropping composites (see the design note).
* Glass over a tiled layer reads cells of 64 to 512 texels; a pane crossing
  a cell corner reads up to four, and a pane's level may differ from the
  one its size alone asks for when kept cells make another cheaper; every
  level gives the same picture, byte for byte, as does the layer in one
  texture.
* A member drawn from one texture into a coarse tile of a group surface is
  prefiltered from its own texture; a member composited minified anywhere
  else is resampled with the composite's kernel, as before.
* On wgpu every texture is read texel by texel by one exact sampler, never
  through the hardware's filtering (D65): a layer in one texture reads as
  the same layer in tiles, byte for byte. This costs more than the
  hardware's filtering did, most on software adapters (llvmpipe); see
  `docs/known-issues.md` "D65 cost".
* Glass over a tiled layer blurs it in parts of the pane, each with a
  gutter as wide as the blur reads: within 1/255 of the same pane over the
  layer in one texture.
* The texture covers the whole layout box, not the visible part: a `Cached`
  around a long list inside a `scrollable` records the entire list.
* Pointer positions in cursors and events follow the layer transform.
  Overlays of scaled, rotated or skewed content open at the layout origin.
* The software backend resamples a composite on the CPU over the pixels it
  covers that the frame's target shows: once while it rests, once per
  frame while it moves.
* Rasters need a drawing target: the viewport the renderer was `reset` to,
  or the texture it records into (iced's `UserInterface::draw` resets).
  A renderer driven by hand begins each frame it captures with
  `TextureRenderer::begin_frame(FrameTarget)` — the physical size and
  scale factor — and captures it with `screenshot_frame`; a raster drawn
  by a renderer neither reset nor begun (a gradient, composite, glass, a
  3D context, on either backend) is an explicit error
  (`testing::unbounded_rasters`) that draws nothing. Nothing waits for the
  present: every draw reads its textures, clips, transformations and
  opacity when it is drawn. On `wgpu` a cache recorded again after a draw
  of it in the same frame is recorded into a new texture, the earlier
  draw keeping its version until the frame's draws are gone
  (`testing::retained_versions`).
* A frame is shown only at the scale it was drawn at. iced tells the
  renderer a window's scale only at the present, so a frame drawn before
  a scale change (a window moved to another monitor, a changed
  `scale_factor`) is not presented: the renderer adopts the new scale and
  the present reports the surface outdated, on which `iced_winit` (0.14)
  redraws at once, at that scale. The window keeps its previous frame
  until then; the first frame presented after the change is drawn at it.
  A capture that cannot be served — `screenshot_frame` for another
  target than the frame was begun for, `Headless::screenshot` of a frame
  drawn at another scale, a window screenshot taken before the redraw —
  is never an image of the wrong frame: an error, or an empty image
  (counted by `testing::frame_mismatches`).
* A generic software composite or 3D context raster whose visible part
  exceeds the software texture limit (below) is not drawn, reported by
  `log::error!` and counted (`testing::oversized_rasters`). Filter and glass
  inputs use their bounded window/stream paths instead of allocating one
  hidden whole-source raster.
* Order follows draw order and layers; there is no explicit z-index.
* Textures are bounded by the device limit (GPU) or 16 384 px and 256 MiB
  (software); larger content is tiled (above), over a window of at most
  2²⁴ texels a side around what is in view (above).
* A record borrows a nested renderer from a pool that holds one per nesting
  depth (a `Cached` inside a `Cached` takes a second one), so nothing is kept
  per cache except its texture. Composites are sampled bilinearly without
  mipmaps:
  keep `supersample ≤ 2 × scale`.
* Native only; wasm is not supported.
* `frosted` blurs a texture this crate recorded, never the screen: there is
  no `backdrop-filter` over arbitrary content without forking the renderer.
* A pane whose source has no completed frame reads a transparent backdrop;
  later reads adopt completed source versions only at frame boundaries.
* Filters on both backends operate on the same premultiplied, encoded
  working bytes. The wgpu boundary converts its native sRGB cache bytes to
  that representation exactly once on load and back once on store. More
  generally the two backends still blend translucent colour in different spaces
  (wgpu in linear light, iced's `tiny_skia` in sRGB-encoded bytes, D62).
  Even on one backend, nested `frosted` content can differ from the
  equivalent named backdrop by a code in the final RGB when the glass
  passes through an extra 8-bit layer recording. The full-frame
  `glass_reach` regression pins the observed differences.
* iced's `web-colors` must be off in the application's `iced` line; a
  build with it on fails to compile, with a message naming the fix.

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

## Gradient paint layers

`gradient(Gradient)` is a decorative leaf that paints a CSS gradient over a
rounded rectangle; compose it with `stack`. It does not own content,
intercept input, or need a `TextureCache`. The gradient itself
(`iced_animate::gradient::Gradient`) covers CSS Images 3/4:

- `linear-`, `radial-` (circle or ellipse, with extent keywords or explicit
  sizes) and `conic-gradient()`, and their `repeating-` forms;
- any number of stops, transition hints, and two-position stops;
- every CSS Color 4 interpolation space, with the four hue methods,
  missing components and premultiplied alpha.

```no_run
use iced::{Color, widget::{container, text}};
use iced_texture_cache::iced_animate::gradient::{Gradient, Interpolation, LineOffset, RectangularSpace, Side};
use iced_texture_cache::{gradient, stack};

let glow = Gradient::linear(Side::Right)
    .stop(Color::from_rgb(1.0, 0.0, 0.1))
    .hint(LineOffset::fraction(0.3))
    .stop(Color::from_rgb(0.1, 0.2, 0.9))
    .with_interpolation(Interpolation::Rectangular(RectangularSpace::Oklab));
let _: iced_texture_cache::Element<'_, ()> = stack![
    gradient(glow).width(320).height(180).border_radius(20.0),
    container(text("Ready to play")).padding(24),
].into();
```

Each pixel is the gradient box-filtered over its footprint, so hard stops,
repeat wraps and the conic seam are anti-aliased, and a repeating gradient
too fine for the pixels converges to its average colour. Colours outside
sRGB are gamut mapped (CSS Color 4 Ray Trace). Output is dithered once
(deterministic blue noise; `.dither(false)` turns it off). Both backends run
the same arithmetic: the software backend per pixel into a retained image
drawn 1:1, the GPU in a shader that mirrors it.

The widget's `opacity` and gradient accept live `Anim` values, read at paint
time and marked `Tier::Paint`. `Motion::to(key, curve, gradient)` animates a
gradient (CSS Images 4 §7.4) and gives a `GradientMix`: one gradient moving
stop by stop, or a cross-fade of gradients that do not interpolate, drawn as
the per-pixel weighted sum on both backends. A change invalidates only the
fill's own area of an enclosing layer, and removing the fill from a layer's
content clears its area without any invalidation from the application. A
gradient whose segments do not fit what the GPU can store in a frame is
drawn from the CPU's raster instead, never as nothing. `.corners(Corners)` sets elliptical corner
radii, and `.gradient_box(..)` paints the gradient over a box other than the
layer's bounds (CSS `no-repeat`). `GradientRenderer` is separate from
`TextureRenderer`, so downstream renderer wrappers delegate only what they
support. See `docs/design/gradient.md` for the pipeline, the CSS drafts it
follows, and every extension and departure.

The Luminate `overview` example has a **Gradients** page. Run
`cargo run -p iced_luminate --example overview --features canvas` from the
workspace root.
