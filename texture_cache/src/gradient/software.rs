//! The software path: the shared per-pixel arithmetic run over the visible
//! device pixels, into a retained image drawn 1:1.

use std::sync::Arc;

use iced_core::image;

use super::{Device, GradientCache, GradientPaint, PaintTerm, RasterSlot};

/// At most this many pixels per image; larger visible areas are drawn as
/// several strips (never nothing).
pub(crate) const STRIP_PIXELS: i64 = 4 * 1024 * 1024;

#[derive(Debug, PartialEq)]
struct Key {
    terms: Arc<[(f32, PaintTerm)]>,
    device: Device,
    visible: [i32; 4],
}

/// A retained raster: the strips of one paint's visible pixels.
#[derive(Debug)]
pub(crate) struct Raster {
    key: Key,
    strips: Vec<(image::Handle, [i32; 4])>,
}

/// The straight (unpremultiplied) byte that `tiny-skia`'s premultiplication
/// (`(c·a + 128 + ((c·a + 128) >> 8)) >> 8`, which iced applies when it
/// loads an RGBA image) turns into `q` at alpha `a`: so the stored
/// premultiplied bytes are exactly the ones computed. `q ≤ a`.
fn unpremultiply(q: u8, a: u8) -> u8 {
    let premultiply = |c: u32| {
        let product = c * u32::from(a) + 128;
        ((product + (product >> 8)) >> 8) as u8
    };
    if a == 0 {
        return 0;
    }
    // Monotone in c, onto 0..=a: the smallest c reaching q.
    let guess = (u32::from(q) * 255 / u32::from(a)).min(255);
    let mut c = guess.saturating_sub(2);
    while c < 255 && premultiply(c) < q {
        c += 1;
    }
    c as u8
}

impl GradientCache {
    /// The images (and their device rectangles) drawing `paint` over the
    /// device pixels `visible` (`[left, top, right, bottom)`), placed by
    /// `device`.
    pub(crate) fn strips(
        &self,
        paint: &GradientPaint,
        device: Device,
        visible: [i32; 4],
    ) -> Vec<(image::Handle, [i32; 4])> {
        let key = Key {
            terms: Arc::clone(paint.terms()),
            device,
            visible,
        };
        let mut slot = self.raster.borrow_mut();
        if let Some(RasterSlot { raster }) = &*slot
            && raster.key == key
        {
            return raster.strips.clone();
        }
        // In `i64`: `visible` may span more than `i32` holds when nothing
        // bounded it (a renderer never reset to a viewport).
        let width = i64::from(visible[2]) - i64::from(visible[0]);
        let rows_per_strip = i32::try_from((STRIP_PIXELS / width.max(1)).max(1)).unwrap_or(1);
        let mut strips = Vec::new();
        let mut top = visible[1];
        while top < visible[3] {
            let bottom = top.saturating_add(rows_per_strip).min(visible[3]);
            let rect = [visible[0], top, visible[2], bottom];
            strips.push((raster(paint.terms(), &device, rect), rect));
            top = bottom;
        }
        *slot = Some(RasterSlot {
            raster: Raster {
                key,
                strips: strips.clone(),
            },
        });
        strips
    }
}

#[allow(clippy::many_single_char_names)] // r, g, b, a; w, h
fn raster(terms: &[(f32, PaintTerm)], device: &Device, rect: [i32; 4]) -> image::Handle {
    let span = |a: i32, b: i32| u32::try_from(i64::from(b) - i64::from(a)).unwrap_or(u32::MAX);
    let (w, h) = (span(rect[0], rect[2]), span(rect[1], rect[3]));
    crate::diagnostics::count_by(
        &crate::diagnostics::gpu().gradient_raster_pixels,
        u64::from(w) * u64::from(h),
    );
    let mut rgba = Vec::with_capacity(w as usize * h as usize * 4);
    // Stock `iced_tiny_skia` stores sRGB-encoded bytes.
    for [r, g, b, a] in device.shade_rect(terms, rect, iced_animate::gradient::Encoding::Srgb) {
        rgba.extend_from_slice(&[
            unpremultiply(r, a),
            unpremultiply(g, a),
            unpremultiply(b, a),
            a,
        ]);
    }
    image::Handle::from_rgba(w, h, rgba)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unpremultiplied_bytes_premultiply_back_exactly() {
        for a in 0..=255u8 {
            for q in 0..=a {
                let c = unpremultiply(q, a);
                let product = u32::from(c) * u32::from(a) + 128;
                let back = ((product + (product >> 8)) >> 8) as u8;
                assert_eq!(back, if a == 0 { 0 } else { q }, "q {q} a {a}");
            }
        }
    }
}
