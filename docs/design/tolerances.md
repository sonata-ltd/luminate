# Test tolerances

The pixel tests compare against a few kinds of expectation. Each assert
states its tolerance and the reason for it. The shared test kit
(`testkit/src/tolerance.rs`, crate `luminate_testkit`) names the tolerances
below as constants, and every pixel assertion uses one of them or a named
local tolerance with its reason.

| What is compared | Tolerance | Constant | Why |
|---|---|---|---|
| CPU arithmetic (kernels, matrices, colour conversions, the software executor) | exact | `EXACT` | Deterministic `f32`/`f64` code: any difference is a change of behaviour. |
| The same pipeline against itself (retained against fresh, tiled against one texture, split against whole, on one backend) | exact | `EXACT` | Invariance is a contract: the same inputs on the same backend give the same bytes. |
| One 8-bit store of a computed value against the exact value it stores | ≤ 1 level per channel | `ROUNDING` | A value near a half-level may round to either neighbouring byte. |
| GPU output against an `f64` reference (`gradient_reference`, `filter_reference`, analytic coverage) | ≤ 2 levels (8-bit) per channel | `GPU_VS_REFERENCE` | GPU `f32` arithmetic and half-float intermediates round differently from the reference. |
| wgpu against tiny-skia | ≤ 8 levels per channel on anti-aliased edges and filtered pixels; exact elsewhere where it is already exact; ≤ 1 px of geometric drift | `CROSS_BACKEND`, `GEOMETRIC_DRIFT_PX` | The backends blend in different spaces (linear light on wgpu, encoded sRGB on tiny-skia, see `docs/known-issues.md`) and rasterise edges with different rules. |
| A categorical check: which object shows at a pixel (red against blue), not how it blends | ≤ 40 levels per channel | `CATEGORY` | The check names an object, so blending differences must not decide it. |

A tolerance wider than these needs a written reason at the assert (for
example the GL backend's `Rgba16Float` fallback for plans that would use
`Rgba32Float`). A test is never loosened to make a failure pass: a failure
that is not understood stays failing and is reported.
