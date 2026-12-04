//! D76: a composite that reads its source's STORED BYTES (a GPU-local copy
//! without the sRGB transfer, one table lookup per colour byte) draws the
//! very bytes the read through the sRGB view (the hardware's decode snapped
//! to its byte by search) draws: every colour byte in every channel, every
//! alpha byte, at whole and fractional places, by each kernel, at full and
//! partial opacity, scaled and turned. The equality is the optimisation's
//! proof on each adapter; `testing::source_byte_copies` shows the bytes
//! path was the one taken.
#![cfg(feature = "wgpu")]
#![allow(clippy::cast_possible_truncation)]

use iced_core::Renderer as _;
use iced_core::renderer::Headless;
use iced_core::{Color, Font, Pixels, Point, Radians, Rectangle, Size};
use iced_texture_cache::iced_animate::transform::Affine;
use iced_texture_cache::testing::{source_byte_copies, source_byte_reads, write_texture_bytes};
use iced_texture_cache::{Composite, FilterQuality, Renderer, TextureCache, TextureRenderer as _};

const SIDE: u32 = 256;
const FRAME: u32 = 320;

fn headless() -> Renderer {
    iced_texture_cache::testing::gpu_permit::weighted(&[], 32, || {
        iced_test::futures::futures::executor::block_on(<Renderer as Headless>::new(
            Font::DEFAULT,
            Pixels(16.0),
            Some("wgpu"),
        ))
    })
    .expect("a GPU adapter is available")
}

/// Texel `(x, y)`: red `x`, green `y`, blue `(7x + y) mod 256`, alpha
/// `x xor y`: every byte in every channel, valid premultiplied colours and
/// invalid ones alike (stored as written).
fn texels() -> Vec<u8> {
    let mut bytes = Vec::with_capacity((SIDE * SIDE * 4) as usize);
    for y in 0..SIDE {
        for x in 0..SIDE {
            bytes.extend_from_slice(&[x as u8, y as u8, (7 * x + y) as u8, (x ^ y) as u8]);
        }
    }
    bytes
}

/// One frame of `source` composited at `at` (logical pixels) by `quality`
/// at `opacity`, turned by `turn` degrees about its centre, with byte reads
/// `on` or off; and how many byte copies it made.
fn frame(
    renderer: &mut Renderer,
    source: &TextureCache,
    at: (f32, f32),
    quality: FilterQuality,
    opacity: f32,
    turn: f32,
    on: bool,
) -> (Vec<u8>, u64) {
    source_byte_reads(on);
    let before = source_byte_copies().0;
    let target = Rectangle::with_size(Size::new(FRAME as f32, FRAME as f32));
    let bounds = Rectangle::new(Point::new(at.0, at.1), Size::new(SIDE as f32, SIDE as f32));
    renderer.reset(target);
    let composite = Composite::new(quality).opacity(opacity);
    let composite = if turn == 0.0 {
        composite
    } else {
        // Turned, and scaled a little, about the frame's centre.
        composite.transform(
            Affine::with_rotation(Radians(turn.to_radians()))
                .then(Affine::with_scale(1.13, 1.13))
                .around(Point::new(FRAME as f32 / 2.0, FRAME as f32 / 2.0)),
        )
    };
    renderer.draw_cached(source, bounds, bounds, target, composite);
    let shot = Headless::screenshot(renderer, Size::new(FRAME, FRAME), 1.0, Color::TRANSPARENT);
    source_byte_reads(true);
    (shot, source_byte_copies().0 - before)
}

#[test]
#[ignore = "needs a GPU adapter"]
fn reading_the_stored_bytes_draws_what_the_search_draws() {
    let mut renderer = headless();
    let source = TextureCache::new();
    assert!(write_texture_bytes(
        &mut renderer,
        &source,
        Size::new(SIDE, SIDE),
        &texels()
    ));
    let mut cases = 0;
    for quality in [
        FilterQuality::CatmullRom,
        FilterQuality::Bilinear,
        FilterQuality::Snap,
    ] {
        for at in [(0.0, 0.0), (3.0, 5.0), (0.37, 0.61), (10.5, 2.25)] {
            for opacity in [1.0, 0.6] {
                for turn in [0.0, 17.0] {
                    let (bytes, copied) =
                        frame(&mut renderer, &source, at, quality, opacity, turn, true);
                    let (search, none) =
                        frame(&mut renderer, &source, at, quality, opacity, turn, false);
                    let what = format!("{quality:?} at {at:?}, opacity {opacity}, turned {turn}");
                    assert!(copied >= 1, "{what}: the bytes path was taken");
                    assert_eq!(none, 0, "{what}: no copy with byte reads off");
                    assert!(
                        search.chunks(4).any(|p| p[3] != 0),
                        "{what}: something was drawn"
                    );
                    let differing = bytes
                        .chunks(4)
                        .zip(search.chunks(4))
                        .filter(|(a, b)| a != b)
                        .count();
                    assert_eq!(differing, 0, "{what}: {differing} pixels differ");
                    cases += 1;
                }
            }
        }
    }
    println!("{cases} cases byte-identical");
}
