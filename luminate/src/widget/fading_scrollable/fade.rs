//! Opt-in alpha fades, without imposing `TextureRenderer` on other scrollables.
use iced::{Padding, Rectangle, Size, Vector};

use iced_texture_cache::{Composite, Record, TextureCache, TextureRenderer};

use super::Axis;

/// Maximum number of alpha strips issued for each faded edge along an axis.
///
/// Caps compositing work to O(1) draw calls per scrollable regardless of DPI or
/// fade length while staying visually smooth across typical edge fades.
const MAX_EDGE_BANDS: u32 = 16;

/// Record content once. With fades on both axes, a second viewport-sized cache
/// applies the vertical mask before the horizontal pass. This keeps composition
/// bounded in both axes instead of building a pixel grid at the corners.
#[allow(clippy::too_many_arguments)]
fn draw<Renderer: TextureRenderer>(
    renderer: &mut Renderer,
    source: &TextureCache,
    intermediate: &TextureCache,
    bounds: Rectangle,
    viewport: &Rectangle,
    edges: Padding,
    opacity: f32,
    content: &mut dyn FnMut(&mut Renderer),
) {
    let Some(visible) = bounds.intersection(viewport) else {
        return;
    };
    if !opacity.is_finite()
        || opacity <= 0.0
        || !bounds.width.is_finite()
        || !bounds.height.is_finite()
        || bounds.width <= 0.0
        || bounds.height <= 0.0
    {
        return;
    }
    let vertical = edges.top > 0.0 || edges.bottom > 0.0;
    let horizontal = edges.left > 0.0 || edges.right > 0.0;
    if !vertical && !horizontal && opacity >= 1.0 {
        renderer.with_layer(visible, &mut *content);
        return;
    }

    let scale = renderer.scale_factor();
    if !scale.is_finite() || scale <= 0.0 {
        renderer.with_layer(visible, &mut *content);
        return;
    }
    let x = (bounds.x * scale).floor();
    let y = (bounds.y * scale).floor();
    let width = ((bounds.x + bounds.width) * scale).ceil() - x;
    let height = ((bounds.y + bounds.height) * scale).ceil() - y;
    let size = Size::new(width as u32, height as u32);
    let recorded = Rectangle::new(
        iced::Point::new(x / scale, y / scale),
        Size::new(width / scale, height / scale),
    );
    let result = renderer.record(source, size, scale, |renderer| {
        renderer.with_translation(Vector::new(-recorded.x, -recorded.y), |renderer| {
            renderer.with_layer(visible, &mut *content);
        });
    });
    // Preserve content when a viewport exceeds the renderer's texture limits.
    if matches!(result, Record::Uncacheable) {
        renderer.with_layer(visible, &mut *content);
        return;
    }

    if vertical && horizontal {
        let result = renderer.record(intermediate, size, scale, |renderer| {
            renderer.with_translation(Vector::new(-recorded.x, -recorded.y), |renderer| {
                composite_axis(
                    renderer,
                    source,
                    recorded,
                    bounds,
                    &visible,
                    edges,
                    Axis::Vertical,
                    1.0,
                );
            });
        });
        if !matches!(result, Record::Uncacheable) {
            composite_axis(
                renderer,
                intermediate,
                recorded,
                bounds,
                &visible,
                edges,
                Axis::Horizontal,
                opacity,
            );
            return;
        }
        // A second texture is optional: preserve the source and vertical mask.
    }

    let axis = if horizontal && !vertical {
        Axis::Horizontal
    } else {
        Axis::Vertical
    };
    composite_axis(
        renderer, source, recorded, bounds, &visible, edges, axis, opacity,
    );
}

/// Composite bounded alpha bands with shared physical-pixel boundaries and one
/// opaque middle band. Corners multiply alpha because each axis is applied once.
#[allow(clippy::too_many_arguments)]
fn composite_axis<Renderer: TextureRenderer>(
    renderer: &mut Renderer,
    cache: &TextureCache,
    recorded: Rectangle,
    bounds: Rectangle,
    visible: &Rectangle,
    edges: Padding,
    axis: Axis,
    opacity: f32,
) {
    let scale = renderer.scale_factor();
    let (origin, length, near, far) = match axis {
        Axis::Vertical => (bounds.y, bounds.height, edges.top, edges.bottom),
        Axis::Horizontal => (bounds.x, bounds.width, edges.left, edges.right),
    };
    // The renderer's tier as it reads (an automatic `Snap` bilinearly).
    let filter = renderer.read_quality();

    for_each_axis_band(origin, length, near, far, scale, |start, end, alpha| {
        let strip = match axis {
            Axis::Vertical => Rectangle {
                y: start,
                height: end - start,
                ..bounds
            },
            Axis::Horizontal => Rectangle {
                x: start,
                width: end - start,
                ..bounds
            },
        };
        if let Some(clip) = strip.intersection(visible) {
            renderer.draw_cached(
                cache,
                recorded,
                recorded,
                clip,
                Composite::new(filter).opacity(opacity * alpha),
            );
        }
    });
}

fn emit_subdivided_pixels(
    start_px: u32,
    end_px: u32,
    max_bands: u32,
    mut emit: impl FnMut(u32, u32),
) {
    let total = end_px.saturating_sub(start_px);
    if total == 0 {
        return;
    }
    let bands = total.min(max_bands.max(1));
    for i in 0..bands {
        let a = start_px + ((u64::from(total) * u64::from(i)) / u64::from(bands)) as u32;
        let b = start_px + ((u64::from(total) * u64::from(i + 1)) / u64::from(bands)) as u32;
        if b > a {
            emit(a, b);
        }
    }
}

fn for_each_axis_band(
    origin: f32,
    length: f32,
    near: f32,
    far: f32,
    scale: f32,
    mut emit: impl FnMut(f32, f32, f32),
) {
    if !origin.is_finite()
        || !length.is_finite()
        || !scale.is_finite()
        || length <= 0.0
        || scale <= 0.0
    {
        return;
    }
    if near <= 0.0 && far <= 0.0 {
        emit(origin, origin + length, 1.0);
        return;
    }

    let first_pixel = (origin * scale).floor();
    let pixel_count = (((origin + length) * scale).ceil() - first_pixel).max(0.0) as u32;
    if pixel_count == 0 {
        return;
    }

    let active_start_px =
        ((origin * scale - first_pixel + 0.5).floor()).clamp(0.0, pixel_count as f32) as u32;
    let active_end_px = (((origin + length) * scale - first_pixel - 0.5).ceil())
        .clamp(active_start_px as f32, pixel_count as f32) as u32;

    let start_px = if near > 0.0 { active_start_px } else { 0 };
    let end_px = if far > 0.0 {
        active_end_px
    } else {
        pixel_count
    };
    if start_px >= end_px {
        return;
    }

    let mut emit_px_band = |a: u32, b: u32| {
        let start = (first_pixel + a as f32) / scale;
        let end = (first_pixel + b as f32) / scale;
        let center = f32::midpoint(start, end);
        let alpha = edge_alpha(center - origin, origin + length - center, near, far);
        if alpha > 0.0 {
            emit(start, end, alpha);
        }
    };

    let near_end_px = if near > 0.0 {
        (((origin + near) * scale).ceil() - first_pixel).clamp(start_px as f32, end_px as f32)
            as u32
    } else {
        start_px
    };
    let far_start_px = if far > 0.0 {
        (((origin + length - far) * scale).floor() - first_pixel)
            .clamp(start_px as f32, end_px as f32) as u32
    } else {
        end_px
    };

    if near_end_px <= far_start_px {
        emit_subdivided_pixels(start_px, near_end_px, MAX_EDGE_BANDS, &mut emit_px_band);
        if near_end_px < far_start_px {
            emit_px_band(near_end_px, far_start_px);
        }
        emit_subdivided_pixels(far_start_px, end_px, MAX_EDGE_BANDS, &mut emit_px_band);
    } else {
        // Fades overlap: split at the peak where near and far ramps meet.
        let crossover = origin + length * (near / (near + far));
        let mid_px = ((crossover * scale).round() - first_pixel)
            .clamp(start_px as f32, end_px as f32) as u32;
        emit_subdivided_pixels(start_px, mid_px, MAX_EDGE_BANDS, &mut emit_px_band);
        emit_subdivided_pixels(mid_px, end_px, MAX_EDGE_BANDS, &mut emit_px_band);
    }
}

fn edge_alpha(distance_near: f32, distance_far: f32, near: f32, far: f32) -> f32 {
    let edge = |distance: f32, length: f32| {
        if length > 0.0 {
            (distance / length).clamp(0.0, 1.0)
        } else {
            1.0
        }
    };
    edge(distance_near, near).min(edge(distance_far, far))
}

type Paint<Renderer> = fn(
    &mut Renderer,
    &TextureCache,
    &TextureCache,
    Rectangle,
    &Rectangle,
    Padding,
    f32,
    &mut dyn FnMut(&mut Renderer),
);
pub(super) struct EdgeFade<Renderer> {
    pub(super) lengths: Padding,
    pub(super) paint: Paint<Renderer>,
}
impl<Renderer: TextureRenderer> EdgeFade<Renderer> {
    pub(super) fn new(lengths: Padding) -> Self {
        let sanitize = |length: f32| {
            if length.is_finite() {
                length.max(0.0)
            } else {
                0.0
            }
        };
        Self {
            lengths: Padding {
                top: sanitize(lengths.top),
                right: sanitize(lengths.right),
                bottom: sanitize(lengths.bottom),
                left: sanitize(lengths.left),
            },
            paint: draw::<Renderer>,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced::Color;
    use iced::advanced::Renderer as _;
    use iced::advanced::renderer::{Headless, Quad};

    #[test]
    fn edges_multiply_real_alpha_on_transparent_background_without_pixel_seams() {
        for scale in [1.0, 1.25, 2.0] {
            let mut renderer = iced_texture_cache::testing::headless_tiny_skia();
            let size = Size::new((80.0 * scale) as u32, (80.0 * scale) as u32);
            // The frame's target, scale included, before anything is drawn.
            let target = iced_texture_cache::FrameTarget::new(size, scale).unwrap();
            renderer.begin_frame(target).unwrap();
            let cache = TextureCache::new();
            let bounds = Rectangle::new(iced::Point::new(10.0, 10.0), Size::new(60.0, 60.0));
            draw(
                &mut renderer,
                &cache,
                &TextureCache::new(),
                bounds,
                &Rectangle::with_size(Size::new(80.0, 80.0)),
                Padding::ZERO.top(20).bottom(20),
                1.0,
                &mut |renderer| {
                    renderer.fill_quad(
                        Quad {
                            bounds,
                            ..Quad::default()
                        },
                        Color::WHITE,
                    );
                },
            );
            let pixels = renderer.screenshot(size, scale, Color::TRANSPARENT);
            let alpha = |x: u32, y: u32| pixels[((y * size.width + x) * 4 + 3) as usize];
            let x = (40.0 * scale) as u32;
            let first = (10.0 * scale).ceil() as u32;
            let last = (70.0 * scale).floor() as u32 - 1;
            assert_eq!(alpha(x, first - 1), 0);
            assert!(alpha(x, first) > 0 && alpha(x, first) < 30, "scale {scale}");
            assert_eq!(alpha(x, (40.0 * scale) as u32), 255);
            assert!(alpha(x, last) > 0 && alpha(x, last) < 30);
            assert_eq!(alpha(x, last + 1), 0);
            for y in first..(30.0 * scale) as u32 {
                assert!(alpha(x, y) > 0, "transparent seam at {y}, scale {scale}");
                assert!(alpha(x, y + 1) >= alpha(x, y));
            }
        }
    }

    fn render_edges(
        edges: Padding,
        scale: f32,
        opacity: f32,
        content_alpha: f32,
        clip: Rectangle,
    ) -> (Vec<u8>, Size<u32>) {
        let mut renderer = iced_texture_cache::testing::headless_tiny_skia();
        let size = Size::new((80.0 * scale) as u32, (80.0 * scale) as u32);
        let target = iced_texture_cache::FrameTarget::new(size, scale).unwrap();
        renderer.begin_frame(target).unwrap();
        let bounds = Rectangle::new(iced::Point::new(10.0, 10.0), Size::new(60.0, 60.0));
        draw(
            &mut renderer,
            &TextureCache::new(),
            &TextureCache::new(),
            bounds,
            &clip,
            edges,
            opacity,
            &mut |renderer| {
                renderer.fill_quad(
                    Quad {
                        bounds,
                        ..Default::default()
                    },
                    Color::from_rgba(1.0, 1.0, 1.0, content_alpha),
                );
            },
        );
        (renderer.screenshot(size, scale, Color::TRANSPARENT), size)
    }

    #[test]
    fn each_edge_can_be_enabled_without_fading_the_other_three() {
        for scale in [1.0, 1.25, 2.0] {
            for side in 0..4 {
                let edges = match side {
                    0 => Padding::ZERO.top(20),
                    1 => Padding::ZERO.right(20),
                    2 => Padding::ZERO.bottom(20),
                    _ => Padding::ZERO.left(20),
                };
                let (pixels, size) = render_edges(
                    edges,
                    scale,
                    1.0,
                    1.0,
                    Rectangle::with_size(Size::new(80.0, 80.0)),
                );
                let alpha = |x: u32, y: u32| pixels[((y * size.width + x) * 4 + 3) as usize];
                let first = (10.0 * scale).ceil() as u32;
                let last = (70.0 * scale).floor() as u32 - 1;
                let center = (40.0 * scale) as u32;
                let samples = [
                    alpha(center, first),
                    alpha(last, center),
                    alpha(center, last),
                    alpha(first, center),
                ];
                for (index, value) in samples.into_iter().enumerate() {
                    if side == index {
                        assert!(
                            value > 0 && value < 30,
                            "side {side}, scale {scale}: {value}"
                        );
                    } else {
                        assert_eq!(value, 255, "unrequested side {index}, scale {scale}");
                    }
                }
            }
        }
    }

    #[test]
    fn simultaneous_axes_multiply_corners_without_seams_or_reapplying_group_opacity() {
        for scale in [1.0, 1.25, 2.0] {
            let (pixels, size) = render_edges(
                Padding::from(20),
                scale,
                0.5,
                0.5,
                Rectangle::with_size(Size::new(80.0, 80.0)),
            );
            let alpha = |x: u32, y: u32| pixels[((y * size.width + x) * 4 + 3) as usize];
            let center = (40.0 * scale) as u32;
            let near = (20.0 * scale) as u32;
            let middle_alpha = alpha(center, center);
            assert!(
                (62..=65).contains(&middle_alpha),
                "opacity must be applied once: {middle_alpha}"
            );
            assert!(alpha(near, near) < alpha(near, center));
            assert!(alpha(near, center) < middle_alpha);
            for x in (11.0 * scale).ceil() as u32..(69.0 * scale).floor() as u32 {
                assert!(alpha(x, center) > 0, "vertical seam at {x}, scale {scale}");
            }
            for y in (11.0 * scale).ceil() as u32..(69.0 * scale).floor() as u32 {
                assert!(
                    alpha(center, y) > 0,
                    "horizontal seam at {y}, scale {scale}"
                );
            }
        }
    }

    #[test]
    fn asymmetric_edges_preserve_the_parent_clip() {
        let clip = Rectangle::new(iced::Point::new(20.0, 20.0), Size::new(40.0, 40.0));
        let (pixels, size) = render_edges(
            Padding {
                top: 10.0,
                right: 8.0,
                bottom: 24.0,
                left: 16.0,
            },
            1.0,
            1.0,
            1.0,
            clip,
        );
        let alpha = |x: u32, y: u32| pixels[((y * size.width + x) * 4 + 3) as usize];
        assert_eq!(alpha(19, 40), 0);
        assert_eq!(alpha(60, 40), 0);
        assert_eq!(alpha(40, 19), 0);
        assert_eq!(alpha(40, 60), 0);
        assert_eq!(alpha(40, 40), 255);
        assert!(alpha(40, 20) > alpha(40, 59));
        assert!(alpha(20, 40) < alpha(59, 40));
    }

    #[test]
    fn invalid_edge_lengths_are_disabled_individually() {
        let fade = EdgeFade::<crate::Renderer>::new(Padding {
            top: f32::NAN,
            right: f32::INFINITY,
            bottom: -4.0,
            left: 12.0,
        });
        assert_eq!(fade.lengths, Padding::ZERO.left(12));
    }

    #[test]
    fn band_count_is_bounded_even_at_huge_fade_lengths_and_hidpi_scales() {
        let collect = |origin: f32, length: f32, near: f32, far: f32, scale: f32| {
            let mut bands = Vec::new();
            for_each_axis_band(origin, length, near, far, scale, |start, end, alpha| {
                bands.push((start, end, alpha));
            });
            bands
        };

        // Single huge edge at 4x HiDPI (20,000 physical pixels in the fade alone).
        let single = collect(0.0, 10_000.0, 5_000.0, 0.0, 4.0);
        assert!(
            single.len() <= (MAX_EDGE_BANDS + 1) as usize,
            "single-edge fade emitted {} bands",
            single.len()
        );
        assert!(single.len() >= 2);
        for pair in single.windows(2) {
            assert!((pair[0].1 - pair[1].0).abs() < 1e-4, "gap between bands");
            assert!(pair[1].2 >= pair[0].2, "alpha must ramp monotonically");
        }

        // Two huge non-overlapping edges at 4x HiDPI.
        let both = collect(0.0, 20_000.0, 5_000.0, 5_000.0, 4.0);
        assert!(
            both.len() <= (2 * MAX_EDGE_BANDS + 1) as usize,
            "double-edge fade emitted {} bands",
            both.len()
        );

        // Overlapping huge fades on a small viewport at 4x HiDPI.
        let overlap = collect(10.0, 200.0, 5_000.0, 5_000.0, 4.0);
        assert!(
            overlap.len() <= (2 * MAX_EDGE_BANDS) as usize,
            "overlapping fade emitted {} bands",
            overlap.len()
        );
        for pair in overlap.windows(2) {
            assert!((pair[0].1 - pair[1].0).abs() < 1e-4, "gap in overlap");
        }
    }
}
