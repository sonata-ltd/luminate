//! Public backend contract for D44 native-storage mip construction.
use crate::{SnapshotRenderer, TextureCache};
use iced_core::{Font, Pixels, Size, renderer::Headless};

fn cap(alpha: u8) -> u8 {
    (0u8..=255)
        .take_while(|byte| {
            let e = f64::from(*byte) / 255.;
            let linear = if e <= 0.04045 {
                e / 12.92
            } else {
                ((e + 0.055) / 1.055).powf(2.4)
            };
            linear <= f64::from(alpha) / 255.
        })
        .last()
        .unwrap()
}

fn reference(mut bytes: Vec<u8>, mut size: Size<u32>, levels: u32) -> (Vec<u8>, Size<u32>) {
    for _ in 0..levels {
        let next = Size::new(
            size.width.div_ceil(2).max(1),
            size.height.div_ceil(2).max(1),
        );
        let mut out = vec![0; next.width as usize * next.height as usize * 4];
        for y in 0..next.height {
            for x in 0..next.width {
                let mut sum = [0u16; 4];
                for dy in 0..2 {
                    for dx in 0..2 {
                        let (sx, sy) = (2 * x + dx, 2 * y + dy);
                        if sx < size.width && sy < size.height {
                            let at = (sy as usize * size.width as usize + sx as usize) * 4;
                            for c in 0..4 {
                                sum[c] += u16::from(bytes[at + c]);
                            }
                        }
                    }
                }
                let mut pixel = sum.map(|v| ((v + 2) / 4) as u8);
                let maximum = cap(pixel[3]);
                for c in &mut pixel[..3] {
                    *c = (*c).min(maximum);
                }
                let at = (y as usize * next.width as usize + x as usize) * 4;
                out[at..at + 4].copy_from_slice(&pixel);
            }
        }
        bytes = out;
        size = next;
    }
    (bytes, size)
}

#[test]
#[ignore = "needs a GPU adapter"]
fn native_snapshot_mips_match_integer_reference_on_repeated_targets() {
    let mut renderer = iced_test::futures::futures::executor::block_on(
        <crate::Renderer as Headless>::new(Font::DEFAULT, Pixels(16.), Some("wgpu")),
    )
    .expect("GPU adapter");
    for (width, height, levels) in [
        (37u32, 29u32, 0u32),
        (37, 29, 1),
        (37, 29, 3),
        (1, 1, 1),
        (257, 9, 2),
    ] {
        let size = Size::new(width, height);
        let mut bytes = Vec::new();
        for y in 0..height {
            for x in 0..width {
                let alpha = ((x * 53 + y * 97 + 13) % 256) as u8;
                let maximum = cap(alpha);
                bytes.extend(
                    [
                        ((x * 31 + y * 7) % 256) as u8,
                        ((x * 13 + y * 17) % 256) as u8,
                        ((x * 3 + y * 43) % 256) as u8,
                    ]
                    .map(|v| v.min(maximum)),
                );
                bytes.push(alpha);
            }
        }
        let source = renderer
            .import_transfer_image(&crate::TransferImage {
                size,
                scale: 1.25,
                encoding: crate::TransferEncoding::LinearPremultipliedEncodedSrgbRgba8,
                bytes: bytes.clone().into(),
            })
            .unwrap();
        let (reduced, reduced_size) = reference(bytes, size, levels);
        for offset in [(0, 0), (2, 1), (-2, -1), (i32::MIN, 0), (i32::MAX, 0)] {
            let target = TextureCache::new();
            let target_size = Size::new(reduced_size.width + 3, reduced_size.height + 2);
            assert!(
                renderer.snapshot_reduce(&source, &target, levels, offset, target_size, 0.625),
                "native snapshot reducer unavailable"
            );
            let image = renderer.export_transfer_image(&target).unwrap();
            assert_eq!(image.size, target_size);
            assert_eq!(image.scale, 0.625);
            let mut expected =
                vec![0; target_size.width as usize * target_size.height as usize * 4];
            for y in 0..target_size.height {
                for x in 0..target_size.width {
                    let sx = i64::from(x) - i64::from(offset.0);
                    let sy = i64::from(y) - i64::from(offset.1);
                    if sx >= 0
                        && sy >= 0
                        && sx < i64::from(reduced_size.width)
                        && sy < i64::from(reduced_size.height)
                    {
                        let from = (sy as usize * reduced_size.width as usize + sx as usize) * 4;
                        let to = (y as usize * target_size.width as usize + x as usize) * 4;
                        expected[to..to + 4].copy_from_slice(&reduced[from..from + 4]);
                    }
                }
            }
            assert_eq!(
                image.bytes.as_ref(),
                expected,
                "{width}x{height} levels{levels} offset{offset:?}"
            );
            // Export followed by a same-frame rebuild must keep the exact
            // output; native allocation retention has its own cache test.
            let old = image.bytes.clone();
            assert!(renderer.snapshot_reduce(&source, &target, levels, offset, target_size, 0.625));
            assert_eq!(
                renderer
                    .export_transfer_image(&target)
                    .unwrap()
                    .bytes
                    .as_ref(),
                old.as_ref()
            );
        }
    }
}
