//! Halving a texture by 2×2 area averages in linear light, premultiplied:
//! how a tiled layer's coarser levels of detail are built from finer
//! content, and how a member's texture is prefiltered for a minified
//! composite.
//!
//! # Colour space
//!
//! Every cache texture holds premultiplied colour. The software backend
//! stores iced's colours sRGB-encoded and premultiplied *after* encoding:
//! a byte is `encode(c) · a` (`iced_tiny_skia` passes iced's colours to
//! tiny-skia unconverted). So a texel is taken to linear light by
//! un-premultiplying, decoding and premultiplying again, `decode(s / a) · a`,
//! and a result goes back the same way.
//!
//! The arithmetic is integer from end to end: the decode is a table of
//! 16-bit linear values (`LINEAR`), the un-premultiply a rounded integer
//! division, the average a sum, and the encode a search of the table for
//! the byte whose linear value, premultiplied, is nearest the average.
//! `shader/reduce.wgsl` has the same byte path, step for step, for a plain
//! unorm texture (`the_gpu_halves_byte_for_byte_as_the_cpu`).
//!
//! On wgpu every cache is [`CACHE_FORMAT`](crate::CACHE_FORMAT), sRGB-typed,
//! holding `encode(c · a)` (gamma-correct linear colour, the only colour
//! contract since D60): the GPU pass recovers each texel's stored bytes from
//! the hardware's decode and averages them exactly as `blend.wgsl`'s
//! `blend_resolve` does (alpha half up; each colour its linear mean, stored
//! as the nearest byte valid at that alpha, D85), written so the target
//! stores those very bytes (D101; `blend::Tables::resolve` is its CPU
//! mirror). The two backends' caches hold different encodings, so they
//! cannot agree bit for bit; each is exact within its own backend.

/// A 2×2 halving of premultiplied, sRGB-encoded texels: the four texels'
/// linear-light, premultiplied average. Texels are `[c, c, c, alpha]` in
/// any channel order with alpha last.
#[cfg(any(feature = "tiny-skia", test))]
#[must_use]
pub(crate) fn average(texels: [[u8; 4]; 4]) -> [u8; 4] {
    let table = linear();
    let alpha_sum: u32 = texels.iter().map(|t| u32::from(t[3])).sum();
    let alpha = (alpha_sum + 2) / 4;
    if alpha == 0 {
        return [0; 4];
    }
    let mut out = [0, 0, 0, alpha as u8];
    for channel in 0..3 {
        // Σ linear(straight) · a, each term at most 65535 · 255.
        let sum: u32 = texels
            .iter()
            .map(|texel| {
                let a = u32::from(texel[3]);
                if a == 0 {
                    return 0;
                }
                let straight = ((u32::from(texel[channel]) * 255 + a / 2) / a).min(255);
                table[straight as usize] * a
            })
            .sum();
        // The byte `b` whose `linear(b) · alpha · 4` is nearest `sum`.
        let straight = nearest(table, alpha * 4, sum);
        out[channel] = ((straight * alpha + 127) / 255) as u8;
    }
    out
}

/// The byte whose linear value times `scale` is nearest `target` (the lower
/// of two equally near). `table` is increasing.
#[cfg(any(feature = "tiny-skia", test))]
fn nearest(table: &[u32; 256], scale: u32, target: u32) -> u32 {
    let value = |b: u32| u64::from(table[b as usize]) * u64::from(scale);
    let target = u64::from(target);
    // The first byte at or above the target.
    let (mut low, mut high) = (0_u32, 255_u32);
    while low < high {
        let middle = low + (high - low) / 2;
        if value(middle) < target {
            low = middle + 1;
        } else {
            high = middle;
        }
    }
    if low > 0 && target - value(low - 1) <= value(low).saturating_sub(target) {
        low - 1
    } else {
        low
    }
}

/// `linear(b)` for every sRGB-encoded byte `b`, in units of 1/65535.
pub(crate) fn linear() -> &'static [u32; 256] {
    static TABLE: std::sync::OnceLock<[u32; 256]> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = [0; 256];
        for (byte, value) in table.iter_mut().enumerate() {
            let c = byte as f64 / 255.0;
            let linear = if c <= 0.040_45 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            };
            *value = (linear * 65535.0).round() as u32;
        }
        table
    })
}

/// Single 2×2 halving pass from `src` (`size.width × size.height` RGBA8
/// texels) into a freshly allocated quarter-sized buffer, reading transparent
/// `[0; 4]` past any odd right or bottom edge.
#[cfg(any(feature = "tiny-skia", test))]
fn halve_once(src: &[u8], size: iced_core::Size<u32>) -> (Vec<u8>, iced_core::Size<u32>) {
    let next = iced_core::Size::new(
        size.width.div_ceil(2).max(1),
        size.height.div_ceil(2).max(1),
    );
    let mut out = vec![0_u8; next.width as usize * next.height as usize * 4];
    let at = |x: u32, y: u32| -> [u8; 4] {
        if x >= size.width || y >= size.height {
            return [0; 4];
        }
        let i = (y as usize * size.width as usize + x as usize) * 4;
        [src[i], src[i + 1], src[i + 2], src[i + 3]]
    };
    for y in 0..next.height {
        for x in 0..next.width {
            let texel = average([
                at(2 * x, 2 * y),
                at(2 * x + 1, 2 * y),
                at(2 * x, 2 * y + 1),
                at(2 * x + 1, 2 * y + 1),
            ]);
            let i = (y as usize * next.width as usize + x as usize) * 4;
            out[i..i + 4].copy_from_slice(&texel);
        }
    }
    (out, next)
}

/// `texels` (rows of `size.width`, premultiplied, four bytes each) halved
/// `levels` times by [`average`]: each step's width and height the previous
/// one's halved, rounded up, a texel past an odd edge taken as transparent.
#[cfg(any(feature = "tiny-skia", test))]
#[must_use]
pub(crate) fn halve(
    texels: &[u8],
    size: iced_core::Size<u32>,
    levels: u32,
) -> (Vec<u8>, iced_core::Size<u32>) {
    if levels == 0 {
        return (texels.to_vec(), size);
    }
    let (mut buffer, mut size) = halve_once(texels, size);
    for _ in 1..levels {
        (buffer, size) = halve_once(&buffer, size);
    }
    (buffer, size)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opaque_black_and_white_average_to_linear_half_grey() {
        let (black, white) = ([0, 0, 0, 255], [255, 255, 255, 255]);
        let grey = average([black, white, white, black]);
        // linear 0.5 is sRGB 188 (0.5 → 0.7354 · 255 = 187.5, nearest 188).
        assert_eq!(grey, [188, 188, 188, 255]);
    }

    #[test]
    fn a_uniform_texel_is_kept() {
        for value in [0_u8, 1, 17, 128, 200, 254, 255] {
            let texel = [value, value / 2, 255 - value, 255];
            assert_eq!(average([texel; 4]), texel);
        }
    }

    #[test]
    fn transparency_does_not_darken() {
        // Half the footprint transparent: half the coverage, the colour kept
        // (an encoded-space average of premultiplied red is the same here,
        // but an un-premultiplied one would not be).
        let red = [255, 0, 0, 255];
        let out = average([red, [0; 4], red, [0; 4]]);
        assert_eq!(out[3], 128);
        assert_eq!(out[0], 128, "premultiplied red at half coverage");
        assert_eq!(&out[1..3], &[0, 0]);
    }

    #[test]
    fn the_table_is_increasing_and_exact_at_the_ends() {
        let table = linear();
        assert_eq!(table[0], 0);
        assert_eq!(table[255], 65535);
        assert!(table.windows(2).all(|pair| pair[0] < pair[1]));
    }

    #[test]
    fn halving_an_odd_size_reads_transparent_past_the_edge() {
        let white = [255_u8, 255, 255, 255];
        let texels: Vec<u8> = (0..3).flat_map(|_| white).collect();
        let (out, size) = halve(&texels, iced_core::Size::new(3, 1), 1);
        assert_eq!(size, iced_core::Size::new(2, 1));
        // Premultiplied white at half and at a quarter coverage.
        assert_eq!(&out[..4], &[128, 128, 128, 128], "two of four texels white");
        assert_eq!(&out[4..8], &[64, 64, 64, 64], "one of four");
    }

    #[test]
    fn halve_matches_iterative_single_steps_across_even_and_odd_sizes() {
        let sizes = [
            iced_core::Size::new(8, 8),
            iced_core::Size::new(16, 16),
            iced_core::Size::new(3, 5),
            iced_core::Size::new(13, 17),
            iced_core::Size::new(1, 7),
        ];
        for size in sizes {
            let mut texels = Vec::with_capacity((size.width * size.height * 4) as usize);
            for y in 0..size.height {
                for x in 0..size.width {
                    let a = (((x * 37 + y * 53) % 256) as u8).max(1);
                    let r = (((x * 19 + y * 11) % 256) * u32::from(a) / 255) as u8;
                    let g = (((x * 7 + y * 29) % 256) * u32::from(a) / 255) as u8;
                    let b = (((x * 41 + y * 3) % 256) * u32::from(a) / 255) as u8;
                    texels.extend_from_slice(&[r, g, b, a]);
                }
            }
            // level = 0 returns exact input.
            let (out0, size0) = halve(&texels, size, 0);
            assert_eq!(size0, size);
            assert_eq!(out0, texels);

            // levels 1..=4 match stepping one level at a time.
            let mut expected_bytes = texels.clone();
            let mut expected_size = size;
            for levels in 1..=4_u32 {
                (expected_bytes, expected_size) = halve(&expected_bytes, expected_size, 1);
                let (actual_bytes, actual_size) = halve(&texels, size, levels);
                assert_eq!(
                    actual_size, expected_size,
                    "size mismatch for {size:?} at level {levels}"
                );
                assert_eq!(
                    actual_bytes, expected_bytes,
                    "byte mismatch for {size:?} at level {levels}"
                );
            }
        }
    }
}
