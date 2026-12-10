//! Bounded 64 MiB LRU cache of decoded premultiplied-sRGB mask images.
//!
//! Storing premultiplied encoded-sRGB RGBA8 ensures bilinear filtering in
//! [`MaskMode::Luminance`](iced_animate::compositing::MaskMode::Luminance)
//! never leaks dark fringes from transparent neighbours:
//! `L_premul = 0.2126·r_p + 0.7152·g_p + 0.0722·b_p == (0.2126·R + 0.7152·G + 0.0722·B) · A`.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use iced_core::image;

/// Maximum resident bytes kept in [`MaskImageCache`] (64 MiB).
const MAX_CACHE_BYTES: usize = 64 << 20;

/// Maximum failure IDs remembered for log-once suppression.
const MAX_LOGGED_FAILURES: usize = 4096;

/// A decoded mask image stored as premultiplied gamma-encoded sRGB RGBA8.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DecodedMaskImage {
    /// Width in texels (`>= 1`).
    pub(crate) width: u32,
    /// Height in texels (`>= 1`).
    pub(crate) height: u32,
    /// Premultiplied gamma-encoded sRGB RGBA8 (`width * height * 4` bytes).
    pub(crate) premul_srgb: Vec<u8>,
}

impl DecodedMaskImage {
    /// Constructs a [`DecodedMaskImage`] from straight-alpha RGBA8 bytes,
    /// returning `None` if dimensions are zero or the slice length does not
    /// match `width * height * 4`.
    #[must_use]
    pub(crate) fn from_straight_rgba(width: u32, height: u32, straight: &[u8]) -> Option<Self> {
        if width == 0 || height == 0 {
            return None;
        }
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(4))?;
        if straight.len() != expected {
            return None;
        }
        Some(Self {
            width,
            height,
            premul_srgb: premultiply_rgba8(straight),
        })
    }

    /// Bilinearly samples premultiplied gamma-encoded sRGB `[r_p, g_p, b_p, a]`
    /// in `0.0..=1.0` at normalised UV coordinates clamped to `[0, 1]²`.
    #[must_use]
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    pub(crate) fn sample_bilinear_premul(&self, uv: [f64; 2]) -> [f32; 4] {
        if !uv[0].is_finite() || !uv[1].is_finite() || self.width == 0 || self.height == 0 {
            return [0.0; 4];
        }
        let u = uv[0].clamp(0.0, 1.0);
        let v = uv[1].clamp(0.0, 1.0);
        let w = self.width as usize;
        let h = self.height as usize;
        let max_x = f64::from(self.width - 1);
        let max_y = f64::from(self.height - 1);
        let cx = (u * f64::from(self.width) - 0.5).clamp(0.0, max_x);
        let cy = (v * f64::from(self.height) - 0.5).clamp(0.0, max_y);
        let x0 = cx.floor() as usize;
        let y0 = cy.floor() as usize;
        let x1 = (x0 + 1).min(w - 1);
        let y1 = (y0 + 1).min(h - 1);
        let tx = cx - x0 as f64;
        let ty = cy - y0 as f64;
        let omx = 1.0 - tx;
        let omy = 1.0 - ty;

        let texel = |x: usize, y: usize| -> [f64; 4] {
            let base = (y * w + x) * 4;
            [
                f64::from(self.premul_srgb[base]),
                f64::from(self.premul_srgb[base + 1]),
                f64::from(self.premul_srgb[base + 2]),
                f64::from(self.premul_srgb[base + 3]),
            ]
        };

        let c00 = texel(x0, y0);
        let c10 = texel(x1, y0);
        let c01 = texel(x0, y1);
        let c11 = texel(x1, y1);
        let inv255 = 1.0 / 255.0;

        std::array::from_fn(|c| {
            let top = c00[c] * omx + c10[c] * tx;
            let bot = c01[c] * omx + c11[c] * tx;
            ((top * omy + bot * ty) * inv255).clamp(0.0, 1.0) as f32
        })
    }
}

/// Premultiplies straight-alpha RGBA8 bytes in encoded sRGB with round-to-nearest.
#[allow(clippy::cast_possible_truncation)]
fn premultiply_rgba8(straight: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(straight.len());
    for px in straight.as_chunks::<4>().0 {
        let a = u16::from(px[3]);
        if a == 0 {
            out.extend_from_slice(&[0, 0, 0, 0]);
        } else if a == 255 {
            out.extend_from_slice(px);
        } else {
            let r = ((u16::from(px[0]) * a + 127) / 255) as u8;
            let g = ((u16::from(px[1]) * a + 127) / 255) as u8;
            let b = ((u16::from(px[2]) * a + 127) / 255) as u8;
            out.extend_from_slice(&[r, g, b, px[3]]);
        }
    }
    out
}

struct CachedEntry {
    image: Arc<DecodedMaskImage>,
    bytes: usize,
    last_used: u64,
}

/// Bounded 64 MiB LRU cache of decoded mask images keyed by [`image::Id`].
#[derive(Default)]
pub(crate) struct MaskImageCache {
    entries: HashMap<image::Id, CachedEntry>,
    bytes: usize,
    clock: u64,
    logged_failures: HashSet<image::Id>,
}

impl MaskImageCache {
    /// Resolves `handle` into a decoded premultiplied-sRGB [`DecodedMaskImage`],
    /// caching the result within the 64 MiB LRU budget.
    ///
    /// Returns `None` (logging once per `id`) when dimensions are invalid, the
    /// `image` feature is disabled for encoded handles, or decoding fails.
    pub(crate) fn resolve(&mut self, handle: &image::Handle) -> Option<Arc<DecodedMaskImage>> {
        let id = handle.id();
        if let Some(entry) = self.entries.get_mut(&id) {
            self.clock = self.clock.wrapping_add(1);
            entry.last_used = self.clock;
            return Some(Arc::clone(&entry.image));
        }

        let decoded = match handle {
            image::Handle::Rgba {
                width,
                height,
                pixels,
                ..
            } => {
                if let Some(img) = DecodedMaskImage::from_straight_rgba(*width, *height, pixels) {
                    img
                } else {
                    self.log_once(id, || {
                        log::warn!(
                            "ignoring invalid RGBA mask image ({width}x{}, {} bytes)",
                            height,
                            pixels.len()
                        );
                    });
                    return None;
                }
            }
            image::Handle::Bytes(..) | image::Handle::Path(..) => {
                #[cfg(feature = "image")]
                {
                    match iced_graphics::image::load(handle) {
                        Ok(buffer) => {
                            let (width, height) = buffer.dimensions();
                            if let Some(img) =
                                DecodedMaskImage::from_straight_rgba(width, height, buffer.as_raw())
                            {
                                img
                            } else {
                                self.log_once(id, || {
                                    log::warn!(
                                        "ignoring decoded mask image with invalid dimensions ({width}x{height})"
                                    );
                                });
                                return None;
                            }
                        }
                        Err(err) => {
                            self.log_once(id, || {
                                log::warn!("failed to decode mask image: {err}");
                            });
                            return None;
                        }
                    }
                }
                #[cfg(not(feature = "image"))]
                {
                    self.log_once(id, || {
                        log::warn!(
                            "cannot decode encoded mask image without the `image` feature on `iced_texture_cache`"
                        );
                    });
                    return None;
                }
            }
        };

        let entry_bytes = decoded.premul_srgb.len();
        let image = Arc::new(decoded);
        if entry_bytes <= MAX_CACHE_BYTES {
            self.evict_for(entry_bytes);
            self.clock = self.clock.wrapping_add(1);
            let _ = self.entries.insert(
                id,
                CachedEntry {
                    image: Arc::clone(&image),
                    bytes: entry_bytes,
                    last_used: self.clock,
                },
            );
            self.bytes = self.bytes.saturating_add(entry_bytes);
        }
        Some(image)
    }

    fn evict_for(&mut self, incoming: usize) {
        while !self.entries.is_empty() && self.bytes.saturating_add(incoming) > MAX_CACHE_BYTES {
            let Some((&oldest_id, _)) = self.entries.iter().min_by_key(|(_, e)| e.last_used) else {
                break;
            };
            if let Some(removed) = self.entries.remove(&oldest_id) {
                self.bytes = self.bytes.saturating_sub(removed.bytes);
            }
        }
    }

    fn log_once(&mut self, id: image::Id, emit: impl FnOnce()) {
        if self.logged_failures.len() >= MAX_LOGGED_FAILURES {
            self.logged_failures.clear();
        }
        if self.logged_failures.insert(id) {
            emit();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn premul_bilinear_avoids_dark_fringe_near_transparent_pixels() {
        // 2x1 image: left pixel opaque white (255,255,255,255), right pixel transparent black (0,0,0,0).
        let img = DecodedMaskImage::from_straight_rgba(2, 1, &[255, 255, 255, 255, 0, 0, 0, 0])
            .expect("valid 2x1");
        // Midpoint between texel centres (u = 0.5): premultiplied [0.5, 0.5, 0.5, 0.5].
        let mid = img.sample_bilinear_premul([0.5, 0.5]);
        for c in mid {
            assert!((c - 0.5).abs() < 1e-5, "expected 0.5, got {mid:?}");
        }
        let lum = iced_animate::compositing::mask::luminance_from_srgb_premul(mid);
        assert!(
            (lum - 0.5).abs() < 1e-5,
            "expected luminance 0.5, got {lum}"
        );
    }

    #[test]
    fn rejects_invalid_rgba_dimensions_without_panicking() {
        let mut cache = MaskImageCache::default();
        let bad = image::Handle::from_rgba(4, 4, vec![255_u8; 4]);
        assert!(cache.resolve(&bad).is_none());
        let zero = image::Handle::from_rgba(0, 4, Vec::new());
        assert!(cache.resolve(&zero).is_none());
    }
}
