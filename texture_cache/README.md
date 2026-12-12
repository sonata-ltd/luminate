# `iced_texture_cache`

Texture caching for [iced](https://iced.rs) 0.14 without an iced fork. Wrap an
expensive subtree in
`Layer`: it is rasterised once into a texture and composited as a single
textured quad on every following frame, optionally translated, scaled,
rotated, skewed or faded by an animated value from `iced_animate`. That is the *compositor tier*
of the animation engine. Moving the image does not run layout or record the
subtree again.

## Minimal example

```rust,no_run
use iced::widget::{column, text};
use iced::Vector;
use iced_texture_cache::iced_animate::{curves::SMOOTH, key, Motion};
use iced_texture_cache::{layer, Element, TextureCache};

struct App {
    motion: Motion,
    // Optional explicit handle when you need manual invalidation or glass reads.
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
            .host(column![layer(text("expensive")).cache(self.cache.clone()).translate(offset)])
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
iced_texture_cache = "0.2"
```

`iced_texture_cache` automatically adapts to `iced`'s `web-colors` feature via
Cargo feature unification (`Rgba8UnormSrgb` / linear blending when `web-colors`
is off; `Rgba8Unorm` / sRGB-encoded blending when `web-colors` is on). Disable
`iced`'s default features and omit `web-colors` if you want gamma-correct
linear blending on wgpu.

`Element` is `iced::Element<'_, Message, Theme, iced_texture_cache::Renderer>`;
every stock iced widget is generic over the renderer, so nothing else in an
application changes. `iced_animate` is re-exported as
`iced_texture_cache::iced_animate` so the versions always match.

## Concepts

### Recording and compositing

`Layer` records its content when the cache is new or invalidated, when the
draw-time theme or base renderer style changes, when the content's size, the
window's scale factor or the supersample factor changes, or — for an uncached
`layer(content)` without an explicit `.cache(handle)` — when the view rebuilds.
Every other frame (idle redraws and compositor-tier animations) it composites
the texture under the effective transform. `translate`, `scale` and `opacity`
take `Anim` values from the engine and bind them at `Tier::Composite`;
`supersample(f)` records at `f` times the device resolution for content that
will be enlarged.

### Invalidation

Invalidation is automatic when the content reacts to an event (captures it,
publishes a message, invalidates layout or widgets, requests a redraw, or
changes its hover appearance) or when the draw-time theme (`iced_core::theme::Base`)
or base `renderer::Style` changes. Uncached `layer(content)` layers also
refresh automatically on view rebuilds so text and colour changes never stick
with stale pixels. Attach `.cache(TextureCache)` when you want a layer's
texture to persist across view rebuilds, and call `TextureCache::invalidate`
for same-size, same-theme content changes inside an explicit cache that occur
without an event; `auto_invalidate(false)` disables event-driven invalidation
(size, scale, shape and theme changes still re-record).
`TextureCache::generation()` counts invalidations.

### Layers and members

`layer(content)` (or `Layer::new(content)`) keeps a private texture in the
widget tree that refreshes on view rebuilds while staying cached across idle
redraws and compositor animations; `.cache(TextureCache)` (or
`Layer::with_cache(cache, content)`) attaches an explicit handle that persists
across view rebuilds until invalidated. A layer's texture holds its **own plane**:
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
texture would be. A pager's pages are layers too, so layers inside a page
stay members.

### 3D rendering contexts

`perspective(distance)` and `perspective_origin` set the perspective a
layer's members are seen through. `transform_style(TransformStyle::Preserve3d)`
keeps the members in 3D. Within their shared context, the layer's own plane
and its members are split back to front in `f64` post-projective space by
`iced_animate::transform::scene`, resolving intersecting planes cleanly. The
splitting has a budget per frame and context (`scene::MAX_FRAGMENTS`
pieces); past it the remaining planes are sorted by depth instead, nothing is
dropped, and a warning is logged once.
Original and near-plane edges receive analytic 1-pixel anti-aliasing, while
shared BSP split edges use crisp top-left ownership so crossing planes meet
without seams or double-blending. On wgpu, contexts draw through a single
static shader (`shader/context.wgsl`) directly inside `iced_wgpu`'s active
render pass using hardware premultiplied alpha blending (zero destination
copies, zero blocking readbacks).
`backface_visibility(Hidden)` drops a plane whose back faces the viewer. At
the pointer position, hit testing selects the front-most eligible plane
whose clipped footprint contains that point. Coplanar ties follow painting
order, and filter overflow is outside the hit box. As in CSS, opacity below
one, corners, a filter, a backdrop filter, a warp or a morph flatten the
members into the layer's plane, and so does a clip between a `Preserve3d`
layer and a member (a `scrollable`, say), which is a grouping property too.
A member flattened into a flat layer has its back judged in that layer's
plane, and the members of a flat layer culled as a hidden back are culled
with it.
The `transform3d` example shows two crossing cards.

### Crispness

`pixel_snap(PixelSnap::LayoutOnly | Auto | Always | Never)` controls whether
the composited texel grid is snapped to the device-pixel grid. `LayoutOnly`
(the default) snaps the discrete part of the origin (the layout box, or the
last resting position during ancestor-driven layout motion) and carries smooth
motion fractionally on top, so rendering never switches modes mid-flight.
`Auto` snaps a pure translation once it is at rest (never while a live scale is
bound); `Always` snaps every frame; `Never` never snaps.
`supersample_in_motion(true)` records at ≥ 1.5× while moving and drops back at
rest (one extra record per rest↔motion transition).

### Transforms

`Layer::transform` takes a CSS transform list (`iced_animate::transform`,
re-exported here as `transform`): `translate`, `rotate`, `scale` (negative
and non-uniform too), `skew`, `skew_x`, `skew_y` and `matrix`, applied in
order about `Layer::transform_origin` (the centre by default). The map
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

Animate a list with `Motion::to(key, curve, list)` (or `Motion::to_with` with
an optional `Option<Size>` reference box), which interpolates the CSS way —
matching functions one by one, the rest by matrix decomposition, 2D or 3D —
against the layout box, which this widget supplies. The texture is recorded
upright and resampled under the whole map every frame, so animating a
transform never re-records or relays out (`Tier::Composite`). Both backends
resample through the same `FilterQuality` kernel and anti-alias the rotated
quad's edges and its rounded corners across one device pixel.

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
`FilterQuality` picks the kernel that does it. On wgpu, composites load the
texels they need one by one (`textureLoad`) and weight them in `f32`, so a
layer drawn from tiles matches itself drawn from one texture. They blend directly
into the active render pass with hardware premultiplied alpha blending:

| Tier | Cost | Look |
|---|---|---|
| `CatmullRom` | up to 16 texel loads (4×4), 2 a row on an axis at integer phase, 1 when snapped | sharpest; keeps moving text and edges crisp |
| `Bilinear` | one bilinear tap (4 texel loads) | glides smoothly, slightly soft while moving |
| `Snap` | snapped geometry; nearest texel when chosen explicitly (bilinear when automatic on software adapters) | always crisp, motion steps by whole device pixels |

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
`Layer::filter_quality` / `Pager::filter_quality` override it per widget. The
tier only affects compositing, so changing it never re-records a texture.

Two caveats, both sharpened versions of the mipmap limitation below: with
`supersample` above 1 the texel grid is finer than the device grid, so the
integer-phase fast path never fires and the full kernel runs on a minification
it cannot fix; and at a `scale` well below 1 `CatmullRom`'s high-frequency
boost makes the aliasing slightly more visible than `Bilinear` does.

### Warping

`Layer::genie` applies a non-affine collapse that `scale` cannot express.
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

`Layer::border_radius` rounds the collapsing shape as well. A rounded corner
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

`Layer::morph` carries the content into another rectangle, the way iOS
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
mirrored by `Layer::transform` shows through the glass the way it is drawn.

```rust,ignore
stack![
    layer(expensive_page()).cache(page.clone()),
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
ring on flat gradients and cost up to sixteen texel loads instead of four.

`border_radius` rounds the pane. It is needed even when the content behind is
already rounded, because a blur spreads outwards: an opaque source under a
square pane bleeds past its own rounding with nothing to cut it back. Nothing
in iced does this for you — `iced_tiny_skia` never reads
`image::Image::border_radius`, and this crate's own composite draws an
unmasked quad — so `Layer::border_radius` exists for the same reason and does
the same thing for a plain cached texture. Both take an `Anim` of
`Corners` (re-exported from `iced_animate`): a plain `f32` or iced
`border::Radius` gives circular corners, `Corners::uniform(rx, ry)` elliptical
ones, and overlapping radii are scaled down together as CSS Backgrounds 3
says. Changing or animating the radii never re-records and never re-blurs.

`frosted` only *reads*: it never records, so pointing any number of panes at
one handle does not break the one-handle-per-widget rule, which is about two
writers. It reads the source's immutable frame-boundary snapshot, as
`Backdrop::of(source)` does; draw order within the reader's frame does not
select a mutable current-frame texture, so a pane shows its source's content
as of the previous frame (its placement is current). Before that renderer has
completed a publishable source frame, the pane's backdrop is defined
transparent and its content still draws. A changed source version is adopted
at the next frame boundary.

Snapshots belong to the renderer/store that drew them. A cache drawn by two
windows has one version per renderer. To read a source drawn by another
window, wrap that window's root in `publishing(publisher, content)` and give
the pane the same identity with `.publisher(publisher)` plus an explicit
`.mapping(..)`. Windows of one luminate compositor share its publication
domain. Independently constructed compositors share a `PublicationScope` and
must include `scope.wakes()` (or its long-lived `wake_task`) in the
application so completed transfers redraw idle readers. Until a publisher is
available, or before its first complete version, the backdrop is transparent;
an ambiguous/unclaimed publisher never binds by draw order.
What `frosted` blurs is always a texture this crate recorded; for what is
painted behind a pane in its own window, use `Layer::backdrop_filter`
(below).

Both backends filter in CSS Filter Effects' working space (premultiplied,
gamma-encoded sRGB), so they draw the same picture from the same radius.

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
a filter, a backdrop filter, a warp or a morph; otherwise the window, so
everything painted before the pane counts, the window's clear colour and
stock iced content included, as a page's canvas does in a browser),
filtered with mirrored edges at its border box, cut by its corners and drawn
under its content. A clip cuts only the result: the mirrored edge stays the
border box (for a pane that is not axis-aligned on screen, the screen-space
bounding box of its border box). `Backdrop` is type-safe: `Backdrop::root()`
returns a `RootBackdrop` exposing only `.edge(...)` (for instance
`Layer::backdrop(Backdrop::root().edge(BackdropEdge::Surrounding))`), while
`Backdrop::of(source)` returns a `NamedBackdrop` exposing `.edge(...)`,
`.mapping(...)` and `.publisher(...)`, so attaching source-only options to a
backdrop root is a compile-time error. A backdrop filter is not a grouping
property: a glass layer takes part in its parent's 3D rendering context as
one plane, and reads what lies behind it (in depth order inside a context, in
painting order outside) over what was painted before. When glass planes are
each partly behind the other, the one painted first does not see the later
one, and the later one sees it filtered. A pane whose backdrop cannot be
prepared (its budget exceeded, say) draws its own content over a transparent
backdrop and logs a warning, rather than disappearing.

Both `FilterList` properties are animatable with `Motion::to` /
`Motion::to_with` (passing `FilterAnimation` for the drop-shadow colour
space): lists interpolate function by function where they correspond, and
switch half way where they do not, as CSS's discrete animation does.

Both backends share one Gaussian kernel computed in `f64` (a true Gaussian;
σ is clamped to 10⁶ texels). The software backend evaluates plans in `f32`;
wgpu runs a single static shader (`shader/effect.wgsl`) on half-float
intermediates (`Rgba16Float`, and `R16Float` for a shadow's one-channel
blur), or on full floats (`Rgba32Float`, `R32Float`) where a chain's gain
would show half-float rounding and the device can render to them. It converts
analytically between sRGB cache textures and the working space on load and
store, without lookup tables. A filtered picture is filtered at full
resolution and reduced for a minified composite; past one texture it is
filtered in chunks with no seam on the GPU — mirrored (backdrop) filters
included, using bounded windowed reductions — whenever a tile side of at least
64 texels fits, falling back to the bounded streaming CPU executor only when
no tile side ≥ 64 fits (such as when blur reach itself exceeds the limit or a
mirrored-mean blur spans a box wider than the limit). See
`docs/design/filter.md`.

### Shadows and ink overflow

`Layer::box_shadow` paints CSS `box-shadow` lists (`iced_animate::shadow::BoxShadow`
/ `BoxShadowList`) around and inside the layer's border box, sharing its
`border_radius` (including elliptical corners). Outer shadows are knocked out
under the border box so they never bleed through a translucent layer; inset
shadows are clipped to the border box; lists paint front-to-back in CSS order
(the first entry on top); and blur takes CSS's blur radius `r = 2σ`
(`with_blur_radius`). Both backends evaluate the same closed-form Gaussian
rounded-rectangle integral (`shader/shadow.wgsl` directly inside iced's active
render pass on wgpu, and retained strip rasters on tiny-skia), automatically
adapting to `iced/web-colors`.

`Layer::text_shadow` paints CSS `text-shadow` lists (`TextShadow` /
`TextShadowList`) over the layer's recorded content alpha through the shared
filter executor. A single text shadow matches `Filter::DropShadow` with
`σ = r / 2` pixel for pixel; multiple text shadows each blur the original
content alpha independently (never casting a shadow of an earlier shadow) and
composite front-to-back beneath the content. When combined with `box_shadow`,
`text_shadow` shadows only the content, never the box shadow.

Neither `box_shadow` nor `text_shadow` establishes a backdrop root, flattens
`TransformStyle::Preserve3d`, or captures pointer hits. Animating either list
runs at `Tier::Composite` without re-recording the layer's content texture.

`Layer::ink_overflow(Padding)` declares host-known paint overflow extending
outside a layer's layout box (for example, custom widget outlines or strokes),
expanding the recorded texture padding, `live_at_rest` clip, culling footprint,
and damage region without shifting layout or hit-test bounds. See
`docs/design/shadows.md`.

### Blend modes, isolation, clip-paths and masks

`Layer::mix_blend_mode` applies any of the 16 CSS Compositing 1 §9–11
`BlendMode`s (`Normal`, `Multiply`, `Screen`, `Overlay`, `Darken`, `Lighten`,
`ColorDodge`, `ColorBurn`, `HardLight`, `SoftLight`, `Difference`, `Exclusion`,
`Hue`, `Saturation`, `Color`, `Luminosity`) against what lies behind the layer.
Non-normal blend modes always evaluate in gamma-encoded sRGB per the CSS
specification on both backends (adapting automatically between linear
`Rgba8UnormSrgb` and `iced/web-colors` `Rgba8Unorm` on wgpu). `Layer::isolation`
switches between `Isolation::Auto` (descendant blend modes pass through the
parent) and `Isolation::Isolate` (allocates a transparent group surface so
descendants blend only with each other — even on a root-level `Layer` directly
over stock iced widgets — without establishing a CSS Backdrop Root, so
`Backdrop::root()` still sees through it). Non-normal `mix_blend_mode` does
establish a Backdrop Root and flattens `TransformStyle::Preserve3d`.

`Layer::clip_path` clips a layer and its members to any CSS `ClipPath`
(`inset` with optional elliptical corners and negative-inset overflow support,
`circle`, `ellipse`, `polygon` with `NonZero` or `EvenOdd`, and cubic Bézier
`path`), rasterised analytically into a cached single-channel mask (`R8Unorm`
on wgpu, `u8` buffer on tiny-skia) fused into the filter/mask pipeline with
seamless chunking past `max_texture_size`. `clip_path` clips pointer
hit-testing in 2D, under `Morph`, and in `Preserve3d` (clicks outside a front
plane pass through to planes behind it), and suppresses native iced overlays
whose anchor lies outside the clip shape.

`Layer::mask` applies a CSS `MaskList` of `MaskLayer`s sourced from
`image::Handle` (`Rgba` always; encoded `Bytes`/`Path` under the `image`
feature), CSS `Gradient`s (linear, radial, conic, repeating), or animated
`GradientMix`es, with `MaskMode::{Alpha, Luminance, MatchSource}` (encoded-sRGB
Rec. 709 luminance over premultiplied bilinear samples for zero dark fringes),
`MaskSize::{Auto, Cover, Contain, Explicit}`, `MaskRepeat::{Repeat, NoRepeat,
Space, Round}` (preserving aspect ratio on coupled `Round` + `Auto` axes),
`Position`, `MaskClip::{BorderBox, NoClip}` (`NoClip` masks outer shadows and
overflow), and bottom-to-top `MaskComposite::{Add, Subtract, Intersect,
Exclude}`. Unlike `clip_path`, `mask` modulates painted alpha only and never
clips pointer events or suppresses native overlays.

All three of `mix_blend_mode`, `clip_path`, and `mask` accept animated
`Anim<T>` handles bound at `Tier::Composite` (never re-recording `own_cache`),
and combine seamlessly with `backdrop_filter` (W3C Filter Effects 2 §2.1 Step 7
`source-over` compositing leaves transparent and unmasked regions untouched
with zero clear-colour holes),
`box_shadow`, `text_shadow`, `filter`, `genie`, and `Preserve3d`. See
`docs/design/compositing.md`.

### Decorative strokes

`DecorationLayer` / `decoration(..)` paints CSS-style decorative lines
(`DecorationLine`: `Solid`, `Double`, `Dotted`, `Dashed`, and $G^2$ `Wavy`,
with `StrokeCap::{Butt, Round, Square}`, `Wave`, `DashPattern`, and
`clip_ends`) using one shared analytic device-space SDF across both backends:

- On **`wgpu`**, `shader/decoration.wgsl` runs directly inside iced's active
  render pass with hardware premultiplied alpha blending and a single 176-byte
  dynamic uniform buffer (zero storage buffers, zero textures — compatible with
  WebGL2 / GLES 3.0 downlevel limits), adapting automatically to
  `iced/web-colors`. Overflow dash arrays exceeding 16 even-expanded segments
  fall back transparently to cached CPU-rasterised strip textures on
  `DecorationCache`.
- On **`tiny-skia`**, the same Rust evaluator rasterises visible pixels into
  retained strip images cached on `DecorationCache` and drawn 1:1 with nearest
  sampling.

Both backends rebase endpoints and fold wave/dash/dot phases in `f64` relative
to a local reference pixel (preventing `f32` precision collapse even at far
scrolled coordinates), conserve energy on sub-pixel hairlines (`thickness < 1`
device pixel), preserve open `Isolation::Isolate` scopes, and capture/replay
losslessly in `DisplayList`s (`Layer::live_at_rest(true)`). `DecorationLayer`
binds its line and opacity at `Tier::Paint` and selectively invalidates only
its own region of an enclosing `Layer` when animated or dropped. Custom widgets
(such as rich-text or CSS layout engines) can call
`DecorationRenderer::draw_decoration(&paint, &cache)` directly under nested
clips without wrapping each span in a widget. See
`docs/design/decorative-strokes.md`.

### Scroll-driven and composed animations

`iced_animate::timeline` (`ScrollTimeline`, `ViewTimeline`, `TimelineRegistry`,
`AnimationRange`, `RangeOffset`, `ViewRangeName`, `ViewInset`, `ScrollAxis`,
`ScrollMetrics`, `ViewMetrics`, `TimelineOptions`, `TimelinePhase`,
`TimelineSample`) and the CSS Animations Level 2 / Web Animations composition
types (`CompositeOperation`, `IterationCompositeOperation`, `Compose`,
`AnimationOptions`, `AnimLayer`, `Discrete`, and `TransformPose`) are
re-exported directly from this crate. Any `Anim<T>` setter on `Layer`
(`opacity`, `transform` via `TransformPose::from_timeline` / `animate` /
`compose`, `perspective`, `perspective_origin`, `filter`, `backdrop_filter`,
`clip_path`, `mask`, `box_shadow`, `text_shadow`, `border_radius`,
`mix_blend_mode`, `translate`, `scale`, `genie`, `morph`) and on
`GradientLayer`, `DecorationLayer`, and `Frosted` accepts both timeline-driven
handles and composed multi-layer stacks (`Anim::compose` /
`TransformPose::compose` mixing clock tracks and scroll/view timelines):

- Composite properties on `Layer` update rendered pixels and pointer
  hit-testing as scroll metrics and composed clock layers advance without
  rebuilding views and without re-recording `own_cache`, settling cleanly to
  `RedrawRequest::Wait` once clock layers finish and scroll is stationary
  (including under `live_at_rest(true)` and `supersample_in_motion(true)`).
- Member `Layer`s invalidate their enclosing parent surface automatically when
  any scroll-driven or composed composite or effect property (including
  `backdrop_filter` and `perspective`) changes.
- Paint-tier widgets (`GradientLayer`, `DecorationLayer`, `Frosted`, and
  `iced_animate::widget::Shape`) selectively invalidate enclosing cached
  `Layer`s only when their driven version or paint changes, remaining 100% idle
  while stationary.

See `docs/design/scroll-timeline.md` and `docs/design/composition.md`.

### Z-order and isolation

A member layer is drawn over its parent's whole plane. Anything else drawn
*after* a `Layer` inside the same parent layer renders **beneath** the
cached texture (iced's layer stack reopens the previous layer
after the texture's clip; the same happens for `image`/`text` vs quads). Put
overlapping siblings in a `stack`, which gives each child its own layer. The
`cache_benchmark` example shows both. Under `Isolation::Auto` (the default), a
member's `mix_blend_mode` reads through its parent to what was painted behind
the parent; wrap the group in `.isolation(Isolation::Isolate)` to confine
sibling blending to the group's own transparent surface.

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

`.fixed_layout(true)` keeps the pages still in the layout and applies the
slide when they are composited instead. A page's layout box then never
moves, so there is nothing for the device grid to quantise, and the frame
the slide comes to rest draws every pixel where the previous frame had it;
the pages snap their layout origin only (`PixelSnap::LayoutOnly`), whatever
`pixel_snap` says. The default keeps the slide in the layout, so hit-testing
and overlays need no correction.

The two axes of a slide are not alike. `x` carries the motion and must stay
fractional or the page steps by whole device pixels; `y` moves only because
the pager interpolates its height between the two pages and centres each one
in the result. Leaving `y` fractional is expensive: with both axes off the
grid the composite runs its full 4×4 (16-texel) Catmull-Rom kernel instead of
collapsing to 8 (2×4) loads when one axis is snapped, and resamples the page
*vertically*, which is the direction text can least afford to lose.
`LayoutOnly` (the default) snaps `y` and the pager's own `x` origin, keeping
only the slide fractional, so the blur level cannot breathe when the
surrounding layout shifts mid-slide. `Auto` snaps `y` and leaves `x` alone —
smooth horizontally, crisp vertically. `Always` snaps both axes; `Never` snaps
neither and is an escape hatch, not a good default.

### Renderer and compositor

`Renderer` and `Compositor` are iced's own wgpu / tiny-skia fallback types
over thin wrappers that add cache storage and a per-window scale factor; iced's
`application(..)` picks them up from the `Element` alias. Backend selection
follows iced (`ICED_BACKEND=wgpu|tiny-skia` forces one);
`TextureRenderer::backend` reports which one is active.

`TextureRenderer` is the trait generic widget code names
(`R: TextureRenderer`); it is **sealed**: implemented by this crate's wgpu,
tiny-skia and fallback renderers only, never outside the crate, since its
operations share the crate's private store state. Code that draws a `Layer`,
`Frosted` or `Pager` needs `SnapshotRenderer`, which is sealed the same way
and retains immutable pixels across frame boundaries, recordings and window
transfers. `TextureRenderer::record` returns
`Record::{Fresh, Reused, Uncacheable}`, and `fits` tells a widget beforehand
whether a texture of a size is allowed (a layer records content too large
for one in tiles). The renderers also implement `iced_animate::DeviceGrid`
(for `iced_animate::widget::Sizer`), reporting their own window's adopted
scale.

On wgpu the adapter must offer storage buffers in fragment shaders and four
bind groups: every Vulkan, Metal and DX12 adapter does, and so does desktop
GL 4.3+ / GLES 3.1+ (the native GL backend, `WGPU_BACKEND=gl`, is supported;
there it draws meshes without MSAA). An adapter without them (WebGL2,
GLES 3.0) is refused with an error, and iced's fallback compositor uses
tiny-skia. An adapter without compute shaders skips the area hash and counts
every redrawn area as changed. A frame with glass on a surface that cannot
be copied from (no `COPY_SRC`: every GL surface, some Vulkan drivers) is
drawn offscreen and copied or blitted to it.
wgpu errors are logged in release builds rather than panicking; a lost
device is logged but not recovered (iced 0.14 recreates surfaces, not
compositors), so the application has to restart its window.

### Colour and formats

When `iced`'s `web-colors` feature is disabled (the recommended configuration),
colour is gamma-correct: iced hands linear colours to wgpu, which blends
them in linear light. iced's own `tiny_skia` backend (stock iced 0.14) hands
the same colours to tiny-skia sRGB-encoded, which blends the encoded
values. Each backend keeps one blending space for everything it draws,
flat and 3D alike: linear light on wgpu, encoded sRGB on tiny-skia.
Exactness is within each backend; the two differ for translucent colour by
design. Equal opacity does not make them equal either: rasterisation,
sampling and colour conversion are each backend's own.

If a downstream crate enables `iced/web-colors` via Cargo feature unification,
`iced_graphics::color::GAMMA_CORRECTION` becomes `false` and
`iced_texture_cache` automatically switches `CACHE_FORMAT` from
`Rgba8UnormSrgb` to `Rgba8Unorm`, selects non-sRGB surfaces, and emits
sRGB-encoded gradients and transfers to match `iced_wgpu`. Disabling iced's
default features (`web-colors` off) is still recommended for gamma-correct
linear blending.

The compositor selects the adapter's first usable surface format matching
iced's colour space (sRGB when gamma correction is enabled, non-sRGB
otherwise, falling back to the first usable format with a warning). When that
first match is `Bgra8UnormSrgb` and the surface also supports
`Rgba8UnormSrgb` (`CACHE_FORMAT`) with the same supported sample counts, the
compositor switches to `Rgba8UnormSrgb` so the window and caches share one
`iced_wgpu` engine (pipelines are per format).

Every wgpu cache uses `CACHE_FORMAT` (`Rgba8UnormSrgb` when gamma correction is
active, `Rgba8Unorm` under `web-colors`). The window and cache share an
`iced_wgpu` engine when their drawing formats and sample counts match.
`RUST_LOG=info` prints the adapter's formats and the selected surface format
once the application installs a `log` backend.

Diagnostics go through `log`, under this crate's module paths: for instance
`RUST_LOG=iced_texture_cache::timing=trace` logs CPU span timings, and
`RUST_LOG=iced_texture_cache::glass=trace` traces glass. The library reads no
environment variables of its own. Running the headless GPU tests is described
in `CONTRIBUTING.md`.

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
| `internal-testing` | no | Enables the whitebox `testing` module, `Layer::test_resolution`, runtime diagnostic counters and the GPU test permits (off in production builds). |

At least one of `wgpu`, `tiny-skia` must be on (`compile_error!` otherwise).
Disabling a backend really removes it from the build. `thread-pool` and
`linux-theme-detection` belong to your own `iced` dependency line.

`web-colors` is enabled by default (matching `iced` 0.14: `Rgba8Unorm` / sRGB-encoded blending). Disable default features and omit `web-colors` for gamma-correct linear blending (`Rgba8UnormSrgb`).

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
  it. The window is coarser only where what is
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
  it; away from such edges the backends agree within 2/255. A singular map
  (determinant zero, or no inverse representable in `f32`, such as `scale(0)`
  or a 90° skew) collapses the layer: it draws nothing and is not hit.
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
  `iced_texture_cache::stack` (or `iced_luminate::widget::stack`), whose layers
  only stack, for members to overflow its viewport. iced's `float` needs
  no replacement: it opens a layer only when floating, in its overlay,
  which is drawn outside any layer's content, so it never cuts a layer's
  members.
* A layer finds its members by drawing its content (`Widget::operate` can
  find a member but cannot draw it). Drawn live, in tiles, or reached for a
  stale member, a layer with `Layer::culled_discovery(true)` draws its
  content only for what is in view and the way to each member whose
  transformed footprint is in view; otherwise it draws all of it. Culled
  discovery works directly with stock `iced::widget::*` containers
  (`column`, `row`, `grid`, `keyed::column`, `container`, `button`,
  `scrollable`, `mouse_area`, `themer`, `stack`, …), `iced_texture_cache`'s
  `Stack` and `Pager`, and third-party widgets without any
  custom widget forks or reporting trait. Discovery refreshes automatically
  when the content's layout, structure, or a scroll offset changes, when a
  member's transformed footprint enters or leaves view, or when the visible
  region moves past the last culled viewport. Culling is opt-in per layer
  (`Layer::culled_discovery(true)`): a widget can forward its tree, layout,
  `operate` and drawing to its content and stay invisible to walks, so the
  layer must be told its content holds no hidden widget whose drawing
  depends on the viewport beyond skipping what lies outside it. Without it
  the layer traverses in full. A culled pass that observes an unexpected
  member order or translation is discarded and redrawn in full.

  ```rust
  use iced::widget::{column, scrollable, text};
  use iced_texture_cache::layer;

  // Forty rows in a live layer in a scrollable, its content trusted: the
  // first frame draws the rows in view, not all forty.
  let rows = column((0..40).map(|i| text(i).height(50).into()));
  let list = layer(rows).live_at_rest(true).culled_discovery(true);
  let _: iced_texture_cache::Element<'_, ()> = layer(scrollable(list).height(100)).into();
  ```
* Clips between a layer and its members have no fixed complexity limit:
  any nest of turned clips intersects to the polygon it is, rendered
  consistently across the supported backends within available resources
  and numerical precision (on wgpu, a frame's clip edges are held in a
  storage buffer that grows as needed). A composite whose clip needs more
  half-planes than the device's storage limit (millions) is not drawn, and
  the error is logged.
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
* Glass over a tiled layer blurs it in parts of the pane, each with a
  gutter as wide as the blur reads: within 1/255 of the same pane over the
  layer in one texture.
* The texture covers the whole layout box, not the visible part: a `Layer`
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
* In a 3D context, planes that meet along a whole shared edge (the faces of a
  cube, folds) have that edge welded (`weld_shared_edges`) and drawn as a
  single crisp cut with zero background bleed, while T-junctions and partial
  contacts anti-alias independently (so up to a quarter of the background can
  show through at fractional positions there). When a context runs past its
  splitting budget, hit testing still uses the exact planes, so a click where
  crossing planes were only depth-sorted can reach the plane drawn underneath.
* Textures are bounded by the device limit (GPU) or 16 384 px and 256 MiB
  (software); larger content is tiled (above), over a window of at most
  2²⁴ texels a side around what is in view (above).
* A record borrows a nested renderer from a pool that holds one per nesting
  depth (a `Layer` inside a `Layer` takes a second one), so nothing is kept
  per cache except its texture (both backends keep at most four).
  A plain layer texture has no mip chain, so a minified composite of it is
  resampled with the composite's kernel: keep `supersample ≤ 2 × scale`.
  Filtered pictures and backdrop reads are read from reduced levels, and
  tiled content from coarser levels of detail.
* Native only; wasm is not supported.
* A backdrop reads only what this crate's renderer painted in the window:
  nothing outside the window, and no other window unless it publishes.
* A pane whose source has no completed frame reads a transparent backdrop;
  later reads adopt completed source versions only at frame boundaries.
* Filters on both backends operate in CSS Filter Effects' premultiplied
  encoded-sRGB working space. On wgpu, `shader/effect.wgsl` converts
  analytically between sRGB cache textures and working space on load and
  store without lookup tables, preserving half-float precision at low alphas.
  More generally, when `web-colors` is off the two backends still blend
  translucent colour in different spaces (wgpu in linear light, iced's
  `tiny_skia` in sRGB-encoded bytes).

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
| `genie` | twelve panels comparing `Layer::genie` across `target_width` values and screen-space corner rounding | none |
| `transform` | `Layer::transform` driven by `Motion::to`: rotation, skew, mirror, a mismatched list, and a turned button | `ANIM_AUTOPLAY=1` flips every 1.5 s |
| `transform3d` | `Layer::transform_style(TransformStyle::Preserve3d)`: two crossing cards, depth-ordered hit-testing, and `BackfaceVisibility::Hidden` | none |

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
(deterministic 64×64 blue noise; `.dither(false)` turns it off). Each
resolved gradient is baked on the CPU into a piecewise-linear ramp in the
renderer's storage encoding, and both backends evaluate it with the same
arithmetic: wgpu with a single static shader (`shader/gradient.wgsl`) inside
iced's active render pass, the software backend with its Rust port into a
retained image drawn 1:1. `GradientPaint::new(source, shape)` takes a
`Gradient`, a `GradientMix` or a `Resolved` gradient, and resolves it again
when its gradient box changes size.

The widget's `opacity` and gradient accept live `Anim` values, read at paint
time and marked `Tier::Paint`. `Motion::to(key, curve, gradient)` animates a
gradient (CSS Images 4 §7.4) and gives a `GradientMix`: one gradient moving
stop by stop, or a cross-fade of gradients that do not interpolate, drawn as
the per-pixel weighted sum on both backends. A change invalidates only the
fill's own area of an enclosing layer, and removing the fill from a layer's
content clears its area without any invalidation from the application.
`.corners(Corners)` sets elliptical corner radii, and `.gradient_box(..)`
paints the gradient over a box other than the layer's bounds (CSS
`no-repeat`). `GradientRenderer` is separate from `TextureRenderer`, so
downstream renderer wrappers delegate only what they support. See
`docs/design/gradient.md` for the pipeline, the CSS drafts it follows, and
every extension and departure.

The Luminate `overview` example has a **Gradients** page. Run
`cargo run -p iced_luminate --example overview --features tokio` from the
workspace root.
