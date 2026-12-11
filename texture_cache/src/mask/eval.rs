//! Combined CSS `clip-path` and `mask` single-channel alpha rasteriser.
//!
//! Reuses [`iced_animate::compositing::clip_path`] and
//! [`iced_animate::compositing::mask`] directly for shape resolution, analytic
//! anti-aliased clip coverage, tile placement, encoded-sRGB Rec. 709 luminance,
//! and Porter–Duff mask stack compositing.

use std::sync::Arc;

use iced_animate::compositing::clip_path::ClipPath;
use iced_animate::compositing::mask::{
    MaskClip, MaskComposite, MaskList, MaskMode, MaskSource, ResolvedMaskTile,
    composite_mask_stack, mask_value_srgb_premul,
};
use iced_animate::gradient::{Encoding, GradientMix, MixTerm, Resolved as ResolvedGradient};
use iced_core::{Rectangle, Size, image};
use rayon::prelude::*;

use crate::effect::TexelRect;

use super::DecodedMaskImage;

/// Minimum pixel count at which mask evaluation parallelises across rows via
/// `rayon`.
const PARALLEL_THRESHOLD: usize = 16_384;

/// Maximum stack-allocated layer slots before falling back to a per-row `Vec`.
const STACK_LAYERS: usize = 8;

enum PreparedSource {
    None,
    Image {
        image: Arc<DecodedMaskImage>,
        tile: ResolvedMaskTile,
    },
    Gradient {
        resolved: Box<ResolvedGradient>,
        tile: ResolvedMaskTile,
    },
    GradientMix {
        terms: Vec<(f32, ResolvedGradient)>,
        tile: ResolvedMaskTile,
    },
}

struct PreparedLayer {
    source: PreparedSource,
    mode: MaskMode,
    composite: MaskComposite,
    clip: MaskClip,
}

impl PreparedLayer {
    #[inline]
    fn sample(&self, point: [f64; 2], box_w: f64, box_h: f64) -> f32 {
        if self.clip == MaskClip::BorderBox
            && (point[0] < 0.0 || point[0] >= box_w || point[1] < 0.0 || point[1] >= box_h)
        {
            return 0.0;
        }
        match &self.source {
            PreparedSource::None => 0.0,
            PreparedSource::Image { image, tile } => {
                let Some(uv) = tile.map_point(point) else {
                    return 0.0;
                };
                mask_value_srgb_premul(image.sample_bilinear_premul(uv), self.mode)
            }
            PreparedSource::Gradient { resolved, tile } => {
                let Some(uv) = tile.map_point(point) else {
                    return 0.0;
                };
                let [tw, th] = tile.tile_size();
                let rgba = resolved.sample_at([uv[0] * tw, uv[1] * th], Encoding::Srgb);
                mask_value_srgb_premul(rgba, self.mode)
            }
            PreparedSource::GradientMix { terms, tile } => {
                let Some(uv) = tile.map_point(point) else {
                    return 0.0;
                };
                let [tw, th] = tile.tile_size();
                let tile_p = [uv[0] * tw, uv[1] * th];
                let mut acc = [0.0_f64; 4];
                for (weight, resolved) in terms {
                    let w = f64::from(*weight);
                    let rgba = resolved.sample_at(tile_p, Encoding::Srgb);
                    for c in 0..4 {
                        acc[c] += w * f64::from(rgba[c]);
                    }
                }
                let rgba = acc.map(|v| v.clamp(0.0, 1.0) as f32);
                mask_value_srgb_premul(rgba, self.mode)
            }
        }
    }
}

pub(crate) fn flatten_gradient_mix(
    mix: &GradientMix,
    tile_size: Size,
) -> Vec<(f32, ResolvedGradient)> {
    let mut out = Vec::new();
    for (weight, term) in mix.terms() {
        if !weight.is_finite() || *weight <= 0.0 {
            continue;
        }
        match term {
            MixTerm::Gradient(grad) => {
                if let Ok(resolved) = grad.resolve(tile_size) {
                    out.push((*weight, resolved));
                }
            }
            MixTerm::Snapshot(snapshot) => {
                for (sub_w, grad) in snapshot.terms() {
                    let combined = *weight * *sub_w;
                    if combined.is_finite()
                        && combined > 0.0
                        && let Ok(resolved) = grad.resolve(tile_size)
                    {
                        out.push((combined, resolved));
                    }
                }
            }
        }
    }
    out
}

/// Rasterises `clip_path` intersected with `mask_list` into a row-major `u8`
/// alpha buffer covering `target_rect` on `grid_origin`'s device texel grid at
/// `scale` texels per logical pixel.
///
/// `grid_origin` is the logical top-left of texel `(0, 0)` of the grid in the
/// same layer-local coordinate space as `content_bounds` (typically `region.position()`).
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::too_many_lines
)]
pub(crate) fn rasterise_combined_mask(
    clip_path: &ClipPath,
    mask_list: &MaskList,
    content_bounds: Rectangle,
    grid_origin: [f64; 2],
    target_rect: TexelRect,
    scale: f32,
    resolve_image: &dyn Fn(&image::Handle) -> Option<Arc<DecodedMaskImage>>,
) -> Vec<u8> {
    let width = usize::try_from(target_rect.x1.saturating_sub(target_rect.x0)).unwrap_or(0);
    let height = usize::try_from(target_rect.y1.saturating_sub(target_rect.y0)).unwrap_or(0);
    let len = width.checked_mul(height).unwrap_or(0);
    if len == 0 {
        return Vec::new();
    }
    if !scale.is_finite() || scale <= 0.0 {
        return vec![0_u8; len];
    }

    let scale_f64 = f64::from(scale);
    // Offset of `target_rect`'s top-left texel (0, 0) in device pixels relative
    // to `content_bounds.position()` (the reference box's origin).
    let dev_dx = (grid_origin[0] - f64::from(content_bounds.x)) * scale_f64 + target_rect.x0 as f64;
    let dev_dy = (grid_origin[1] - f64::from(content_bounds.y)) * scale_f64 + target_rect.y0 as f64;

    let mut clip_bytes = vec![255_u8; len];
    if !clip_path.is_none() {
        let resolved = clip_path.resolve(content_bounds.size());
        if resolved.is_empty() {
            clip_bytes.fill(0);
            return clip_bytes;
        }
        if !resolved.is_none() {
            let rx = dev_dx.round();
            let ry = dev_dy.round();
            let whole_aligned = (dev_dx - rx).abs() <= 1e-3 && (dev_dy - ry).abs() <= 1e-3;
            if whole_aligned
                && let (Ok(x0), Ok(y0), Ok(w_i32), Ok(h_i32)) = (
                    i32::try_from(rx as i64),
                    i32::try_from(ry as i64),
                    i32::try_from(width),
                    i32::try_from(height),
                )
                && let (Some(x1), Some(y1)) = (x0.checked_add(w_i32), y0.checked_add(h_i32))
            {
                resolved.rasterise_alpha([x0, y0, x1, y1], scale, &mut clip_bytes);
            } else {
                for (row_idx, row) in clip_bytes.chunks_exact_mut(width).enumerate() {
                    let py = (dev_dy + row_idx as f64 + 0.5) as f32;
                    for (col_idx, out) in row.iter_mut().enumerate() {
                        let px = (dev_dx + col_idx as f64 + 0.5) as f32;
                        let cov = resolved.coverage_at([px, py], scale);
                        *out = (cov.clamp(0.0, 1.0) * 255.0).round() as u8;
                    }
                }
            }
        }
    }

    if mask_list.is_none() {
        return clip_bytes;
    }

    let box_size = content_bounds.size();
    let prepared: Vec<PreparedLayer> = mask_list
        .layers()
        .iter()
        .map(|layer| {
            let source = match layer.source() {
                MaskSource::Image(handle) => resolve_image(handle)
                    .and_then(|image| {
                        let intrinsic = Size::new(image.width as f32, image.height as f32);
                        let tile = layer.resolve_tile(box_size, Some(intrinsic))?;
                        Some(PreparedSource::Image { image, tile })
                    })
                    .unwrap_or(PreparedSource::None),
                MaskSource::Gradient(grad) => layer
                    .resolve_tile(box_size, None)
                    .and_then(|tile| {
                        let [tw, th] = tile.tile_size();
                        let resolved = grad.resolve(Size::new(tw as f32, th as f32)).ok()?;
                        Some(PreparedSource::Gradient {
                            resolved: Box::new(resolved),
                            tile,
                        })
                    })
                    .unwrap_or(PreparedSource::None),
                MaskSource::GradientMix(mix) => layer
                    .resolve_tile(box_size, None)
                    .and_then(|tile| {
                        let [tw, th] = tile.tile_size();
                        let terms = flatten_gradient_mix(mix, Size::new(tw as f32, th as f32));
                        (!terms.is_empty()).then_some(PreparedSource::GradientMix { terms, tile })
                    })
                    .unwrap_or(PreparedSource::None),
                _ => PreparedSource::None,
            };
            PreparedLayer {
                source,
                mode: layer.mode(),
                composite: layer.composite(),
                clip: layer.clip(),
            }
        })
        .collect();

    let box_w = f64::from(box_size.width);
    let box_h = f64::from(box_size.height);
    let inv_scale = 1.0 / scale_f64;
    let logical_x0 = dev_dx * inv_scale;
    let logical_y0 = dev_dy * inv_scale;
    let layer_count = prepared.len();

    let eval_row = |row_idx: usize, row: &mut [u8]| {
        let by = logical_y0 + (row_idx as f64 + 0.5) * inv_scale;
        let mut heap_stack = if layer_count > STACK_LAYERS {
            vec![(MaskComposite::Add, 0.0_f32); layer_count]
        } else {
            Vec::new()
        };
        let mut arr_stack = [(MaskComposite::Add, 0.0_f32); STACK_LAYERS];

        for (col_idx, out) in row.iter_mut().enumerate() {
            let clip_byte = *out;
            if clip_byte == 0 {
                continue;
            }
            let bx = logical_x0 + (col_idx as f64 + 0.5) * inv_scale;
            let p = [bx, by];
            let mask_val = if layer_count <= STACK_LAYERS {
                for (slot, layer) in arr_stack[..layer_count].iter_mut().zip(&prepared) {
                    *slot = (layer.composite, layer.sample(p, box_w, box_h));
                }
                composite_mask_stack(&arr_stack[..layer_count])
            } else {
                for (slot, layer) in heap_stack.iter_mut().zip(&prepared) {
                    *slot = (layer.composite, layer.sample(p, box_w, box_h));
                }
                composite_mask_stack(&heap_stack)
            };
            let combined = f64::from(mask_val) * (f64::from(clip_byte) / 255.0);
            *out = (combined.clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    };

    if len >= PARALLEL_THRESHOLD {
        clip_bytes
            .par_chunks_exact_mut(width)
            .enumerate()
            .for_each(|(row_idx, row)| eval_row(row_idx, row));
    } else {
        for (row_idx, row) in clip_bytes.chunks_exact_mut(width).enumerate() {
            eval_row(row_idx, row);
        }
    }

    clip_bytes
}
