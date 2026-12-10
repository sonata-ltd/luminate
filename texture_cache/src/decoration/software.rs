//! Software decoration path: evaluates the analytic device-space SDF over
//! visible device pixels into retained strip images drawn 1:1 with nearest
//! sampling.

use iced_animate::__internal::dither;
use iced_animate::decoration::DecorationLine;
use iced_animate::gradient::Encoding;
use iced_core::image;

use super::{DecorationCache, DecorationPaint, Device, RasterSlot};

/// At most this many pixels per strip image; larger visible areas split into
/// horizontal strips.
pub(crate) const STRIP_PIXELS: i64 = 4 * 1024 * 1024;

#[derive(Debug)]
struct Key {
    line: DecorationLine,
    device: Device,
    visible: [i32; 4],
}

impl PartialEq for Key {
    fn eq(&self, other: &Self) -> bool {
        self.visible == other.visible
            && self.device.exact_eq(&other.device)
            && self.line.exact_eq(&other.line)
    }
}

impl Eq for Key {}

/// A retained software raster: the strips of one decoration paint's visible
/// pixels.
#[derive(Debug)]
pub(crate) struct Raster {
    key: Key,
    strips: Vec<(image::Handle, [i32; 4])>,
}

/// The straight (unpremultiplied) byte that `tiny-skia`'s premultiplication
/// (`(c·a + 128 + ((c·a + 128) >> 8)) >> 8`) turns back into `q` at alpha `a`.
fn unpremultiply(q: u8, a: u8) -> u8 {
    let premultiply = |c: u32| {
        let product = c * u32::from(a) + 128;
        ((product + (product >> 8)) >> 8) as u8
    };
    if a == 0 {
        return 0;
    }
    let guess = (u32::from(q) * 255 / u32::from(a)).min(255);
    let mut c = guess.saturating_sub(2);
    while c < 255 && premultiply(c) < q {
        c += 1;
    }
    c as u8
}

impl DecorationCache {
    /// Returns the retained strip images (and their device rectangles) drawing
    /// `paint` over `visible` (`[left, top, right, bottom)`), placed by
    /// `device`. Idle frames hit the cache and perform zero re-rasterisation.
    pub(crate) fn strips(
        &self,
        paint: &DecorationPaint,
        device: Device,
        visible: [i32; 4],
    ) -> Vec<(image::Handle, [i32; 4])> {
        let key = Key {
            line: paint.line().clone(),
            device,
            visible,
        };
        let mut slot = self.raster.borrow_mut();
        if let Some(RasterSlot { raster }) = &*slot
            && raster.key == key
        {
            return raster.strips.clone();
        }
        let width = i64::from(visible[2]) - i64::from(visible[0]);
        let rows_per_strip = i32::try_from((STRIP_PIXELS / width.max(1)).max(1)).unwrap_or(1);
        let mut strips = Vec::new();
        let mut top = visible[1];
        while top < visible[3] {
            let bottom = top.saturating_add(rows_per_strip).min(visible[3]);
            let rect = [visible[0], top, visible[2], bottom];
            strips.push((raster(paint.line(), &device, rect), rect));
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
fn raster(line: &DecorationLine, device: &Device, rect: [i32; 4]) -> image::Handle {
    let span = |a: i32, b: i32| u32::try_from(i64::from(b) - i64::from(a)).unwrap_or(u32::MAX);
    let (w, h) = (span(rect[0], rect[2]), span(rect[1], rect[3]));
    let mut rgba = Vec::with_capacity(w as usize * h as usize * 4);
    for [r, g, b, a] in device.shade_rect(line, rect, Encoding::Srgb, dither::Storage::AsComputed) {
        rgba.extend_from_slice(&[
            unpremultiply(r, a),
            unpremultiply(g, a),
            unpremultiply(b, a),
            a,
        ]);
    }
    image::Handle::from_rgba(w, h, rgba)
}
