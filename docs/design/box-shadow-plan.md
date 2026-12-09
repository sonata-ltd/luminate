# Shadows (item 5): plan

**Status: a plan. Nothing here is implemented.**

Item 5 of the CSS feature list asks for box shadows (blur radius, spread,
inset, rounded corners, several per box, a cheap analytic path where
possible, a blur path otherwise) and text shadows (blur the recorded alpha of
the text, tint and offset it). This note is the simplified plan: one
closed-form evaluator for the rounded rectangle, the filter executor that
already exists for everything else, and the ink-overflow hook that is already
in the scene.

## Units

CSS's shadow blur is a *radius* r, and the Gaussian it means has standard
deviation σ = r / 2 (CSS Backgrounds 3 §7.1.1). `DropShadow::with_blur` and
`Frosted::radius` already take σ. The new builders say which they take:
`with_blur_radius(r)` on the shadow types. Spread and offsets are pixel
lengths.

## API sketch

```rust
// iced_animate::shadow (backend-free, Animatable / Interpolate)
pub struct BoxShadow { offset: Vector, blur_radius: f32, spread: f32, color: Color, inset: bool }
pub struct BoxShadowList(Arc<[BoxShadow]>); // painted first to last, as CSS lists them
pub struct TextShadow { offset: Vector, blur_radius: f32, color: Color }
pub struct TextShadowList(Arc<[TextShadow]>);

// iced_texture_cache
Layer::box_shadow(impl Into<Anim<BoxShadowList>>)   // shares the layer's Corners
Layer::text_shadow(impl Into<Anim<TextShadowList>>) // over the recorded alpha
Layer::ink_overflow(Padding)                        // host-declared ink, see below
```

Both lists interpolate as CSS shadow lists do (Web Animations: pad the
shorter list with transparent zero shadows; an inset and an outset shadow
in the same position do not interpolate and switch at 0.5), through the
existing `Interpolate` trait, so `Motion::to`, keyframes and driven
progress work unchanged.

## Box shadow: closed form

The shadow of a rounded rectangle is its coverage convolved with a 2D
Gaussian. The rectangle part is separable and exact:

`S(x, y) = ¼ · [erf((x − x₀)/(σ√2)) − erf((x − x₁)/(σ√2))] · [erf((y − y₀)/(σ√2)) − erf((y − y₁)/(σ√2))]`

Rounded corners are not separable. Use the standard rounded-rectangle
shadow (the Evan Wallace construction): for each pixel, integrate along y
with a few fixed Gaussian samples (about 4 per σ-band, centred on the
pixel's row), and for each sample row take the exact `erf` difference across
x between that row's left and right edges of the (spread-adjusted)
rounded rectangle, where the corner arcs move the edges in. That is one
shader function and one Rust function with the same arithmetic, about one
8-bit level from a true Gaussian, well inside CSS's "each pixel within 5%".

- **Spread** grows or shrinks the rectangle and its radii as CSS Backgrounds
  3 §7.1.1 specifies (radii grow by the spread, with the ratio rule for
  small radii; negative spread shrinks them, clamped at zero), then
  `normalise_radii` (in `iced_animate`'s internal `geometry`) applies the
  overlap rule.
- **Outer shadows** are cut out under the border box: multiply by
  `1 − coverage(border box)` using the existing `geometry::coverage`, so the
  shadow never shows through a translucent box.
- **Inset shadows** are the same evaluator on the inverted shape (the
  padding box minus the spread rectangle), clipped to the padding box.
- **Several shadows** draw back to front in one pass (the first in the list
  on top), each term the closed form above.
- **Both backends:** wgpu evaluates the function in a small paint primitive
  drawn inside iced's render pass, following the `GradientRenderer` pattern
  (a tight quad, a uniform block, premultiplied blending); tiny-skia runs
  the Rust port into a retained raster drawn 1:1, as gradients do.
- **The blur path** stays for what the closed form cannot do: a shadow of
  anything but a rounded rectangle goes through the existing drop-shadow
  pass of the filter executor.

## Text shadow

Text has no closed form. A text shadow is the existing drop-shadow pass
applied to the text's recorded alpha: record the text into the layer's
texture (as `AnimatedText`'s composited path already does), then run one
`DropShadow` per shadow (σ = r / 2, offset, colour) under the text. Both
backends already run this pass; no new kernel is needed.

## Ink overflow

`VisualEffects::ink_outset` (`texture_cache/src/node/picture.rs`) is the
hook: it is the one place a layer's own-plane ink overflow feeds extent,
culling, damage and group-surface bounds, and today it returns zero. Item 5
makes it return the shadow lists' outset (`blur_radius + spread + |offset|`
per side, outer shadows only). A host that knows its ink overflow (a CSS
engine does) can also declare it with `Layer::ink_overflow(Padding)`, so no
new widget-to-layer protocol is needed. A shadow under the content is a new
`GroupOp` variant only if it must be drawn under the group as one picture;
a shadow of the layer's own box is drawn at the composite and needs none.

## Tests to write

- Unit, CPU, exact: the closed form against itself at symmetric points; the
  spread rule for radii (CSS examples); list interpolation (padding, inset
  against outset).
- Unit, CPU: the closed form against a brute-force supersampled `f64`
  convolution (a test helper, not a crate), within 1 level, over σ from 0 to
  large, sharp and rounded corners, negative spread, inset.
- Pixels on tiny-skia: an outer, an inset and a multiple shadow against the
  `f64` helper; the knockout under a translucent box.
- Pixels on wgpu (ignored without an adapter): the same scenes against the
  `f64` helper within 2 levels, and against tiny-skia within the
  cross-backend tolerance (`tolerances.md`).
- Scene: ink overflow grows the layer's extent, culling keeps a box whose
  shadow reaches into view, and damage covers the shadow when it moves.
- Text shadow: the drop-shadow pass over recorded text matches a
  `DropShadow` filter on the same layer exactly.
