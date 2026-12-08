//! Independent f64 geometry reference for warped (projected) texture reads.
//!
//! This module intentionally shares no clipping, mip selection or sampling
//! code with `iced_texture_cache`. A source texel is a constant unit square;
//! the result is the exact area average over a convex projected footprint.

use crate::Pixel;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Point {
    pub x: f64,
    pub y: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rect {
    pub x0: f64,
    pub y0: f64,
    pub x1: f64,
    pub y1: f64,
}

fn clip_axis(
    polygon: &[Point],
    inside: impl Fn(Point) -> bool,
    intersection: impl Fn(Point, Point) -> Point,
) -> Vec<Point> {
    let mut out = Vec::new();
    let Some(mut previous) = polygon.last().copied() else {
        return out;
    };
    let mut previous_inside = inside(previous);
    for &current in polygon {
        let current_inside = inside(current);
        match (previous_inside, current_inside) {
            (true, true) => out.push(current),
            (true, false) => out.push(intersection(previous, current)),
            (false, true) => {
                out.push(intersection(previous, current));
                out.push(current);
            }
            (false, false) => {}
        }
        previous = current;
        previous_inside = current_inside;
    }
    out
}

/// Clips a convex polygon to an axis-aligned half-open rectangle. Boundary
/// ownership does not alter area, so closed comparisons are used.
pub fn clip_rect(polygon: &[Point], rect: Rect) -> Vec<Point> {
    let intersect_x = |x: f64, a: Point, b: Point| {
        let t = (x - a.x) / (b.x - a.x);
        Point {
            x,
            y: a.y + t * (b.y - a.y),
        }
    };
    let intersect_y = |y: f64, a: Point, b: Point| {
        let t = (y - a.y) / (b.y - a.y);
        Point {
            x: a.x + t * (b.x - a.x),
            y,
        }
    };
    let p = clip_axis(
        polygon,
        |p| p.x >= rect.x0,
        |a, b| intersect_x(rect.x0, a, b),
    );
    let p = clip_axis(&p, |p| p.x <= rect.x1, |a, b| intersect_x(rect.x1, a, b));
    let p = clip_axis(&p, |p| p.y >= rect.y0, |a, b| intersect_y(rect.y0, a, b));
    clip_axis(&p, |p| p.y <= rect.y1, |a, b| intersect_y(rect.y1, a, b))
}

pub fn area(polygon: &[Point]) -> f64 {
    let Some(mut previous) = polygon.last().copied() else {
        return 0.0;
    };
    let mut twice = 0.0;
    for &current in polygon {
        twice += previous.x * current.y - previous.y * current.x;
        previous = current;
    }
    twice.abs() * 0.5
}

/// Exact level-zero box average of `source` over `quad`. The denominator is
/// the original quad area: texels outside `logical` or `source_clip` are
/// transparent and still count. `source` is row-major premultiplied RGBA.
pub fn box_average(
    source: &[Pixel],
    width: usize,
    height: usize,
    quad: [Point; 4],
    logical: Rect,
    source_clip: Option<Rect>,
) -> Pixel {
    polygon_average(source, width, height, &quad, logical, source_clip)
}

/// Exact level-zero area average over an arbitrary convex projected
/// footprint. The denominator is the original polygon's area: transparent
/// logical exterior and an optional source clip never renormalise it.
pub fn polygon_average(
    source: &[Pixel],
    width: usize,
    height: usize,
    polygon: &[Point],
    logical: Rect,
    source_clip: Option<Rect>,
) -> Pixel {
    assert_eq!(source.len(), width * height);
    let denominator = area(polygon);
    if !(denominator.is_finite() && denominator > 0.0) {
        return [0.0; 4];
    }
    let active = source_clip.map_or_else(
        || clip_rect(polygon, logical),
        |clip| clip_rect(&clip_rect(polygon, logical), clip),
    );
    if active.is_empty() {
        return [0.0; 4];
    }
    let min_x = active
        .iter()
        .map(|p| p.x)
        .fold(f64::INFINITY, f64::min)
        .floor()
        .max(logical.x0.floor()) as i64;
    let max_x = active
        .iter()
        .map(|p| p.x)
        .fold(f64::NEG_INFINITY, f64::max)
        .ceil()
        .min(logical.x1.ceil()) as i64;
    let min_y = active
        .iter()
        .map(|p| p.y)
        .fold(f64::INFINITY, f64::min)
        .floor()
        .max(logical.y0.floor()) as i64;
    let max_y = active
        .iter()
        .map(|p| p.y)
        .fold(f64::NEG_INFINITY, f64::max)
        .ceil()
        .min(logical.y1.ceil()) as i64;
    let mut sum = [0.0; 4];
    for y in min_y..max_y {
        for x in min_x..max_x {
            let cell = Rect {
                x0: x as f64,
                y0: y as f64,
                x1: x as f64 + 1.0,
                y1: y as f64 + 1.0,
            };
            let weight = area(&clip_rect(&active, cell));
            if weight == 0.0 {
                continue;
            }
            let sx = x - logical.x0 as i64;
            let sy = y - logical.y0 as i64;
            if sx < 0 || sy < 0 || sx as usize >= width || sy as usize >= height {
                continue;
            }
            let pixel = source[sy as usize * width + sx as usize];
            for channel in 0..4 {
                sum[channel] += pixel[channel] * weight;
            }
        }
    }
    sum.map(|value| value / denominator)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g20_narrow_projective_footprint_retains_positive_area() {
        // Exact f32 coefficients from G20 ReadMap, evaluated independently
        // in f64. Device(80,10), L=(-3827,10), U=(0,0), upper16393.443:
        // w is7812.25..7814.25, so this particular map is fully visible.
        let polygon = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]].map(|[dx, dy]| {
            let x = 3907.0 + dx;
            let w = 2.0 * x - 1.75;
            Point {
                x: (4.0 * x - 1.5) / w,
                y: (4.0 * x + 16384.0 * dy - 3.5) / w,
            }
        });
        let width = polygon[0].x - polygon[1].x;
        assert!(width > 6.5e-8 && width < 6.6e-8);
        assert!(area(&polygon) > 1.3e-7);
        // The existing f32 absolute quotient collapses this real width.
        assert_eq!(polygon[0].x as f32, polygon[1].x as f32);
        let black = vec![[0.0, 0.0, 0.0, 255.0]; 8 * 8];
        let value = polygon_average(
            &black,
            8,
            8,
            &polygon,
            Rect {
                x0: 0.0,
                y0: 0.0,
                x1: 8.0,
                y1: 8.0,
            },
            None,
        );
        assert!(value[..3].iter().all(|&x| x == 0.0));
        assert!((value[3] - 255.0).abs() < 1e-5);
    }

    #[test]
    fn dyadic_thin_area_is_translation_invariant() {
        let width = 2.0_f64.powi(-24);
        for x in [0.0, 2.0, 256.0, 65536.0] {
            let p = [
                Point { x, y: 0.0 },
                Point {
                    x: x + width,
                    y: 0.0,
                },
                Point {
                    x: x + width,
                    y: 2.0,
                },
                Point { x, y: 2.0 },
            ];
            assert_eq!(area(&p), 2.0 * width);
        }
    }

    #[test]
    fn rotated_quad_has_exact_area() {
        let diamond = [
            Point { x: 1.0, y: 0.0 },
            Point { x: 2.0, y: 1.0 },
            Point { x: 1.0, y: 2.0 },
            Point { x: 0.0, y: 1.0 },
        ];
        assert_eq!(area(&diamond), 2.0);
        assert_eq!(
            area(&clip_rect(
                &diamond,
                Rect {
                    x0: 0.0,
                    y0: 0.0,
                    x1: 1.0,
                    y1: 1.0
                }
            )),
            0.5
        );
    }

    #[test]
    fn transparent_exterior_remains_in_the_denominator() {
        let white = [[1.0; 4]];
        let quad = [
            Point { x: 0.0, y: 0.0 },
            Point { x: 2.0, y: 0.0 },
            Point { x: 2.0, y: 1.0 },
            Point { x: 0.0, y: 1.0 },
        ];
        assert_eq!(
            box_average(
                &white,
                1,
                1,
                quad,
                Rect {
                    x0: 0.0,
                    y0: 0.0,
                    x1: 1.0,
                    y1: 1.0
                },
                None
            ),
            [0.5; 4]
        );
    }

    #[test]
    fn fractional_source_clip_does_not_admit_bright_outside_colour() {
        let source = [[0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]];
        let quad = [
            Point { x: 0.0, y: 0.0 },
            Point { x: 2.0, y: 0.0 },
            Point { x: 2.0, y: 1.0 },
            Point { x: 0.0, y: 1.0 },
        ];
        let got = box_average(
            &source,
            2,
            1,
            quad,
            Rect {
                x0: 0.0,
                y0: 0.0,
                x1: 2.0,
                y1: 1.0,
            },
            Some(Rect {
                x0: 0.25,
                y0: 0.0,
                x1: 0.75,
                y1: 1.0,
            }),
        );
        assert_eq!(got, [0.0, 0.0, 0.0, 0.25]);
    }

    #[test]
    fn five_vertex_footprint_has_an_independent_analytic_weighted_mean() {
        let source = [0.0, 40.0, 80.0, 120.0].map(|red| [red, 0.0, 0.0, 255.0]);
        // A2x2 square without half of its bottom-right texel. The area is
        //7/2 and red mass is0+40+80+120/2=180, hence mean360/7.
        let mut polygon = [
            Point { x: 0.0, y: 0.0 },
            Point { x: 2.0, y: 0.0 },
            Point { x: 2.0, y: 1.0 },
            Point { x: 1.0, y: 2.0 },
            Point { x: 0.0, y: 2.0 },
        ];
        let logical = Rect {
            x0: 0.0,
            y0: 0.0,
            x1: 2.0,
            y1: 2.0,
        };
        for _ in 0..2 {
            assert_eq!(area(&polygon), 3.5);
            assert_eq!(
                polygon_average(&source, 2, 2, &polygon, logical, None),
                [360.0 / 7.0, 0.0, 0.0, 255.0]
            );
            polygon.reverse();
        }
    }
}
