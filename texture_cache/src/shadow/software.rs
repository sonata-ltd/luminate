//! Software box-shadow path: evaluates the closed-form shadow arithmetic over
//! visible device pixels into retained strip images drawn 1:1 with nearest
//! sampling.

use iced_animate::__internal::dither;
use iced_animate::gradient::Encoding;
use iced_animate::shadow::BoxShadowList;
use iced_core::image;

use super::{Device, RasterSlot, ShadowCache, ShadowPaint};

/// At most this many pixels per strip image; larger visible areas split into
/// horizontal strips.
pub(crate) const STRIP_PIXELS: i64 = 4 * 1024 * 1024;

#[derive(Debug)]
struct Key {
    shadows: BoxShadowList,
    device: Device,
    visible: [i32; 4],
}

impl PartialEq for Key {
    fn eq(&self, other: &Self) -> bool {
        self.visible == other.visible
            && self.device.exact_eq(&other.device)
            && self.shadows.exact_eq(&other.shadows)
    }
}

impl Eq for Key {}

/// A retained software raster: the strips of one shadow paint's visible pixels.
#[derive(Debug)]
pub(crate) struct Raster {
    key: Key,
    strips: Vec<(image::Handle, [i32; 4])>,
}

/// Precomputed 24-bit fixed-point reciprocals `ceil(2^24 / a)` for `a in 0..=255`
/// (`RECIP[0] = 0`).
///
/// For every `num in 0..=65535` and `a in 1..=255`, `(num * RECIP[a]) >> 24`
/// equals `num / a` with zero rounding error because the excess `num * e` is
/// strictly below `65536 < 2^24 / 255 = 65793`.
const UNPREMULTIPLY_RECIP: [u32; 256] = {
    let mut table = [0_u32; 256];
    let mut a = 1_u32;
    while a < 256 {
        table[a as usize] = (1_u32 << 24).div_ceil(a);
        a += 1;
    }
    table
};

/// The straight (unpremultiplied) byte that `tiny-skia`'s premultiplication
/// (`(c·a + 128 + ((c·a + 128) >> 8)) >> 8`) turns back into `q` at alpha `a`.
///
/// Exact closed form with zero divisions and zero loops: `(t + (t >> 8)) >> 8 >= q`
/// holds for `q >= 1` if and only if `t = c·a + 128 >= 255·q + 1`, giving
/// `c = min(floor((255·q - 128 + a) / a), 255)`.
#[inline]
pub(crate) fn unpremultiply(q: u8, a: u8) -> u8 {
    if a == 0 || q == 0 {
        return 0;
    }
    if q >= a {
        return 255;
    }
    if a == 255 {
        return q;
    }
    let num = u64::from(q) * 255 + u64::from(a) - 128;
    ((num * u64::from(UNPREMULTIPLY_RECIP[usize::from(a)])) >> 24).min(255) as u8
}

impl ShadowCache {
    /// Returns the retained strip images (and their device rectangles) drawing
    /// `paint` over `visible` (`[left, top, right, bottom)`), placed by
    /// `device`. Idle frames hit the cache and perform zero re-rasterisation.
    pub(crate) fn strips(
        &self,
        paint: &ShadowPaint,
        device: Device,
        visible: [i32; 4],
    ) -> Vec<(image::Handle, [i32; 4])> {
        let key = Key {
            shadows: paint.shadows().clone(),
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
            strips.push((raster(paint.shadows(), &device, rect), rect));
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

#[allow(clippy::many_single_char_names)] // w, h
fn raster(shadows: &BoxShadowList, device: &Device, rect: [i32; 4]) -> image::Handle {
    let span = |a: i32, b: i32| u32::try_from(i64::from(b) - i64::from(a)).unwrap_or(u32::MAX);
    let (w, h) = (span(rect[0], rect[2]), span(rect[1], rect[3]));
    let rgba =
        device.shade_rect_straight(shadows, rect, Encoding::Srgb, dither::Storage::AsComputed);
    image::Handle::from_rgba(w, h, rgba)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_unpremultiply_matches_reference_round_trip_for_all_256x256_pairs() {
        let premultiply = |c: u8, a: u8| -> u8 {
            let product = u32::from(c) * u32::from(a) + 128;
            ((product + (product >> 8)) >> 8) as u8
        };
        let reference = |q: u8, a: u8| -> u8 {
            if a == 0 {
                return 0;
            }
            let guess = (u32::from(q) * 255 / u32::from(a)).min(255);
            let mut c = guess.saturating_sub(2);
            while c < 255 && premultiply(c as u8, a) < q {
                c += 1;
            }
            c as u8
        };

        for a in 0..=255_u8 {
            for q in 0..=255_u8 {
                let got = unpremultiply(q, a);
                let ref_c = reference(q, a);
                if a == 0 {
                    assert_eq!(got, 0, "a=0 must return 0 at q={q}");
                } else if q <= a {
                    // Both must premultiply back to bit-identical `q` in tiny-skia.
                    assert_eq!(
                        premultiply(got, a),
                        q,
                        "fast unpremultiply failed exact round-trip at q={q}, a={a} (got c={got})"
                    );
                    assert_eq!(
                        premultiply(got, a),
                        premultiply(ref_c, a),
                        "fast vs reference premultiplied mismatch at q={q}, a={a}"
                    );
                } else {
                    // Out-of-range premultiplied inputs clamp to 255 identically.
                    assert_eq!(got, 255, "q > a must clamp to 255 at q={q}, a={a}");
                    assert_eq!(got, ref_c);
                }
            }
        }
    }
}
