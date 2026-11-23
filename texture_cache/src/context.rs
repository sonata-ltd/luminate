//! Drawing a 3D rendering context: its planes in the exact order
//! [`scene::order`] gives, intersections and all, with four coverage samples
//! per pixel on both backends.
//!
//! Every edge inside a context — the planes' own outlines, the lines where
//! two planes cut each other and the seams of a split — is resolved by
//! sample coverage, not by an analytic ramp: two pieces of one plane meet
//! along a shared edge, and each sample belongs to exactly one of them, so
//! nothing cracks, haloes or blends twice. Each piece is shaded once per
//! pixel, at the pixel's centre, through its plane's own inverse map, so
//! pieces of one plane shade alike and a split is invisible. Translucent
//! planes blend back to front per sample.
//!
//! The samples sit at the four standard positions WebGPU guarantees for 4×
//! multisampling, and a sample on an edge belongs to the piece the edge is a
//! top or left edge of, as a GPU's rasteriser decides it; the software
//! rasteriser here follows both, so the two backends draw alike.
//!
//! [`scene::order`]: iced_animate::transform::scene::order

use iced_animate::transform::scene::{self, BackfaceVisibility, Fragment};
use iced_animate::transform::{Affine, Homography, Matrix3d};
use iced_core::{Point, Rectangle, Size, border};

use crate::texture_cache::TextureCache;

#[cfg(any(feature = "tiny-skia", test))]
/// The four sample positions of 4× multisampling, within a pixel.
pub(crate) const SAMPLES: [(f32, f32); 4] = [
    (0.375, 0.125),
    (0.875, 0.375),
    (0.125, 0.625),
    (0.625, 0.875),
];

/// One plane of a 3D rendering context, as a
/// [`TextureRenderer::draw_context`](crate::TextureRenderer::draw_context)
/// draws it: a recorded texture placed in the context by a 4×4 matrix.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ContextPlane {
    /// The texture the plane shows.
    pub cache: TextureCache,
    /// Where the texture lies in the plane's own layout space, padding
    /// included.
    pub bounds: Rectangle,
    /// The plane's box in the same space: what is drawn, ordered and hit.
    pub content: Rectangle,
    /// From the plane's layout space to the space the context is drawn into.
    pub transform: Matrix3d,
    /// Whether the plane is drawn while its back faces the viewer.
    pub backface: BackfaceVisibility,
    /// Its opacity, `0.0..=1.0`.
    pub opacity: f32,
    /// The box's corners, rounded in the plane's own space.
    pub corners: border::Radius,
    /// How the texture is reconstructed, as a composite of it would be.
    pub filter: crate::FilterQuality,
    /// The clips of the layers around the plane, in the space the context
    /// is drawn into: its pieces are cut to it before they are covered, so
    /// the samples resolve the clip's edges too.
    pub(crate) clip: Option<crate::clip::ClipPolygon>,
    /// The box whose corners are rounded, when it is more than `content`:
    /// for one tile of a layer, the whole layer's.
    pub(crate) shape: Option<Rectangle>,
    /// For a tile of a layer, or a surface of part of one: the layer's
    /// rectangle and texels per unit. Its texture is read as a window of the
    /// layer's texel grid, with the arithmetic the whole layer is read with.
    pub(crate) window: Option<(Rectangle, f32)>,
}

impl ContextPlane {
    /// The rectangle the texture is read through: its own, or its layer's.
    pub(crate) fn layer(&self) -> Rectangle {
        self.window.map_or(self.bounds, |(layer, _)| layer)
    }

    /// The box whose corners are rounded.
    pub(crate) fn shape(&self) -> Rectangle {
        self.shape.unwrap_or(self.content)
    }

    /// The texture of `cache`, recorded over `bounds`, showing `content`
    /// under `transform`; visible from behind, opaque and square.
    #[must_use]
    pub fn new(
        cache: TextureCache,
        bounds: Rectangle,
        content: Rectangle,
        transform: Matrix3d,
    ) -> Self {
        Self {
            cache,
            bounds,
            content,
            transform,
            backface: BackfaceVisibility::Visible,
            opacity: 1.0,
            corners: border::Radius::default(),
            filter: crate::FilterQuality::Bilinear,
            clip: None,
            shape: None,
            window: None,
        }
    }

    /// The plane as the scene geometry orders and hit-tests it.
    #[must_use]
    pub fn as_scene_plane(&self) -> scene::Plane {
        scene::Plane {
            transform: self.transform,
            bounds: self.content,
            backface: self.backface,
        }
    }
}

/// A context ready to rasterise: its pieces in drawing order, in device
/// pixels, and what each plane needs to shade them.
#[derive(Debug, Clone)]
pub(crate) struct Prepared {
    /// The device pixels the context covers, whole pixels, within the clip.
    pub(crate) device: Rectangle,
    /// Back to front: each piece's plane and its outline in device pixels,
    /// wound clockwise on screen (with `y` down).
    pub(crate) pieces: Vec<(usize, Vec<Point>)>,
    /// For each plane: from device pixels to its layout space.
    pub(crate) to_local: Vec<Homography>,
}

/// Orders `planes`, drawn into a space that `to_device` maps to device
/// pixels at `scale` device pixels per unit, and lays the pieces out in
/// device pixels within `clip` (device pixels). `None` when nothing
/// finite is visible.
pub(crate) fn prepare(
    planes: &[ContextPlane],
    to_device: Affine,
    scale: f32,
    clip: Rectangle,
) -> Option<Prepared> {
    let scene: Vec<scene::Plane> = planes.iter().map(ContextPlane::as_scene_plane).collect();
    let fragments = scene::order(&scene, scale);
    let to_device_h = Homography::from(to_device);

    let mut to_local = Vec::with_capacity(planes.len());
    for plane in planes {
        // A plane that cannot be inverted draws nothing: `order` leaves out
        // what does not draw, so this only guards the inverse.
        to_local.push(
            (to_device_h * plane.transform.flatten())
                .inverse()
                .unwrap_or(Homography::new([0.0; 9])),
        );
    }

    let mut pieces = Vec::with_capacity(fragments.len());
    let (mut min, mut max) = (
        Point::new(f32::MAX, f32::MAX),
        Point::new(f32::MIN, f32::MIN),
    );
    for Fragment { plane, polygon, .. } in fragments {
        let mut outline: Vec<Point> = polygon.iter().map(|p| to_device.map_point(*p)).collect();
        if !outline.iter().all(|p| p.x.is_finite() && p.y.is_finite()) {
            continue;
        }
        // Cut to the plane's clip, in device pixels.
        if let Some(clip) = &planes[plane].clip {
            let Some(clip) = clip.map_affine(to_device) else {
                continue;
            };
            outline = clip.cut(&outline);
            outline.dedup();
            if outline.len() > 1 && outline.first() == outline.last() {
                let _ = outline.pop();
            }
            if outline.len() < 3 {
                continue;
            }
            if twice_area(&outline) < 0.0 {
                outline.reverse();
            }
        }
        if twice_area(&outline) < 0.0 {
            outline.reverse();
        }
        for p in &outline {
            min = Point::new(min.x.min(p.x), min.y.min(p.y));
            max = Point::new(max.x.max(p.x), max.y.max(p.y));
        }
        pieces.push((plane, outline));
    }
    if pieces.is_empty() {
        return None;
    }
    let covered = Rectangle::new(min, Size::new(max.x - min.x, max.y - min.y));
    let device = whole_pixels(covered.intersection(&clip)?);
    (device.width >= 1.0 && device.height >= 1.0 && crate::geometry::is_finite(device)).then_some(
        Prepared {
            device,
            pieces,
            to_local,
        },
    )
}

/// Twice the signed area of `polygon`: positive when it winds clockwise on
/// screen (with `y` down).
fn twice_area(polygon: &[Point]) -> f32 {
    let n = polygon.len();
    (0..n)
        .map(|i| {
            let (a, b) = (polygon[i], polygon[(i + 1) % n]);
            a.x * b.y - b.x * a.y
        })
        .sum()
}

/// `rect` grown outwards to whole pixels.
fn whole_pixels(rect: Rectangle) -> Rectangle {
    let (left, top) = (rect.x.floor(), rect.y.floor());
    let (right, bottom) = ((rect.x + rect.width).ceil(), (rect.y + rect.height).ceil());
    Rectangle::new(Point::new(left, top), Size::new(right - left, bottom - top))
}

#[cfg(any(feature = "tiny-skia", test))]
/// Whether the sample at `p` belongs to the convex `polygon`, wound
/// clockwise on screen: strictly inside every edge, or on an edge that is a
/// top edge (horizontal, running right) or a left edge (running up) — the
/// rule a GPU rasteriser applies, so that a sample on an edge two pieces
/// share belongs to exactly one of them.
pub(crate) fn covers(polygon: &[Point], p: Point) -> bool {
    let n = polygon.len();
    if n < 3 {
        return false;
    }
    (0..n).all(|i| {
        let (a, b) = (polygon[i], polygon[(i + 1) % n]);
        let (dx, dy) = (
            f64::from(b.x) - f64::from(a.x),
            f64::from(b.y) - f64::from(a.y),
        );
        // A repeated vertex is no edge at all.
        if dx == 0.0 && dy == 0.0 {
            return true;
        }
        let edge = edge_function(a, b, p);
        if edge > 0.0 {
            true
        } else if edge < 0.0 {
            false
        } else {
            (dy == 0.0 && dx > 0.0) || dy < 0.0
        }
    })
}

#[cfg(any(feature = "tiny-skia", test))]
/// Which side of the edge from `a` to `b` the point `p` lies on: positive on
/// the inside of a clockwise polygon. Evaluated from the endpoints in a fixed
/// order whichever way the edge runs, so that the two pieces sharing an edge
/// see exactly opposite values and never both claim, or both refuse, a
/// point on it.
fn edge_function(a: Point, b: Point, p: Point) -> f64 {
    let (first, second, sign) = if (a.x, a.y) <= (b.x, b.y) {
        (a, b, 1.0)
    } else {
        (b, a, -1.0)
    };
    let (dx, dy) = (
        f64::from(second.x) - f64::from(first.x),
        f64::from(second.y) - f64::from(first.y),
    );
    let (px, py) = (
        f64::from(p.x) - f64::from(first.x),
        f64::from(p.y) - f64::from(first.y),
    );
    sign * (dx * py - dy * px)
}

/// Rasterises `prepared` on the CPU: straight RGBA8 over `prepared.device`,
/// every piece shaded at the pixel centre and covered per sample, blended
/// back to front per sample, then resolved by averaging. `textures[i]` is
/// plane `i`'s texture, `None` if it has none.
#[cfg(feature = "tiny-skia")]
#[allow(clippy::too_many_lines)] // one rasteriser, read top to bottom
pub(crate) fn rasterise(
    prepared: &Prepared,
    planes: &[ContextPlane],
    textures: &[Option<crate::resample::Texels<'_>>],
) -> Vec<u8> {
    use crate::resample::Kernel;

    let (width, height) = (
        prepared.device.width as usize,
        prepared.device.height as usize,
    );
    // Premultiplied, in the texture's channel order, four samples a pixel.
    let mut samples = vec![[0.0_f32; 4]; width * height * 4];
    let origin = prepared.device.position();

    for (plane, outline) in &prepared.pieces {
        let (Some(texels), Some(info)) = (&textures[*plane], planes.get(*plane)) else {
            continue;
        };
        let to_local = prepared.to_local[*plane];
        // Addressed in the layer's texel grid, then moved by the texture's
        // whole-texel offset in it: `Resample::run`'s arithmetic.
        let layer = info.layer();
        let [offset_x, offset_y, layer_w, layer_h] = info.window.map_or(
            [
                0.0,
                0.0,
                texels.size.width as f32,
                texels.size.height as f32,
            ],
            |(whole, scale)| crate::geometry::tile_window(info.bounds, whole, scale),
        );
        let per_unit = (layer_w / layer.width, layer_h / layer.height);
        let radii = <[f32; 4]>::from(info.corners);
        let shape = info.shape();
        // As the GPU picks its kernel (see `Kernel::for_filter`).
        let kernel = Kernel::for_filter(info.filter);
        let (mut min, mut max) = (
            Point::new(f32::MAX, f32::MAX),
            Point::new(f32::MIN, f32::MIN),
        );
        for p in outline {
            min = Point::new(min.x.min(p.x), min.y.min(p.y));
            max = Point::new(max.x.max(p.x), max.y.max(p.y));
        }
        let x0 = ((min.x - origin.x).floor().max(0.0)) as usize;
        let y0 = ((min.y - origin.y).floor().max(0.0)) as usize;
        let x1 = ((max.x - origin.x).ceil().max(0.0) as usize).min(width);
        let y1 = ((max.y - origin.y).ceil().max(0.0) as usize).min(height);
        for row in y0..y1 {
            for column in x0..x1 {
                let corner = Point::new(origin.x + column as f32, origin.y + row as f32);
                let covered: Vec<usize> = SAMPLES
                    .iter()
                    .enumerate()
                    .filter(|(_, (sx, sy))| {
                        covers(outline, Point::new(corner.x + sx, corner.y + sy))
                    })
                    .map(|(index, _)| index)
                    .collect();
                if covered.is_empty() {
                    continue;
                }
                let centre = Point::new(corner.x + 0.5, corner.y + 0.5);
                let Some(local) = to_local.map_point(centre) else {
                    continue;
                };
                let jacobian = crate::geometry::jacobian(to_local, centre);
                let corners = crate::geometry::corner_coverage(
                    Point::new(local.x - shape.x, local.y - shape.y),
                    shape.size(),
                    radii,
                    jacobian,
                );
                let weight = info.opacity * corners;
                if weight <= 0.0 {
                    continue;
                }
                let colour = texels
                    .sample_window(
                        kernel,
                        (local.x - layer.x) * per_unit.0,
                        (local.y - layer.y) * per_unit.1,
                        (offset_x as i64, offset_y as i64),
                        (layer_w, layer_h),
                    )
                    .map(|channel| channel / 255.0 * weight);
                let at = (row * width + column) * 4;
                for index in covered {
                    let sample = &mut samples[at + index];
                    let keep = 1.0 - colour[3];
                    for channel in 0..4 {
                        sample[channel] = colour[channel] + sample[channel] * keep;
                    }
                }
            }
        }
    }

    let mut out = vec![0_u8; width * height * 4];
    for (pixel, chunk) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let mut sum = [0.0_f32; 4];
        for sample in &samples[pixel * 4..pixel * 4 + 4] {
            for channel in 0..4 {
                sum[channel] += sample[channel];
            }
        }
        let resolved = sum.map(|channel| channel * 255.0 / 4.0);
        crate::resample::write_straight(chunk, resolved, 1.0);
    }
    out
}

#[cfg(test)]
#[allow(clippy::many_single_char_names)] // points and their coordinates
mod tests {
    use super::*;

    fn square(x: f32, y: f32, side: f32) -> Vec<Point> {
        vec![
            Point::new(x, y),
            Point::new(x + side, y),
            Point::new(x + side, y + side),
            Point::new(x, y + side),
        ]
    }

    /// Two pieces sharing an edge: every sample on it belongs to exactly
    /// one of them.
    #[test]
    fn a_shared_edge_gives_each_sample_to_one_piece() {
        let left = square(0.0, 0.0, 2.0);
        let right = square(2.0, 0.0, 2.0);
        let top = square(0.0, -2.0, 2.0);
        for y in [0.0_f32, 0.5, 1.0, 1.5] {
            let on_edge = Point::new(2.0, y + 0.25);
            assert!(
                covers(&left, on_edge) != covers(&right, on_edge),
                "{on_edge:?}"
            );
        }
        let on_top = Point::new(1.0, 0.0);
        assert_ne!(covers(&left, on_top), covers(&top, on_top));
    }

    /// A clip's cut can repeat a vertex; the repeat is no edge, and the
    /// piece still covers its inside (found by the flat-against-3D property
    /// test, where a clipped, morphed plane vanished on the CPU alone).
    #[test]
    fn a_repeated_vertex_does_not_empty_a_piece() {
        let mut piece = square(0.0, 0.0, 4.0);
        piece.push(piece[0]);
        assert!(covers(&piece, Point::new(2.0, 2.0)));
    }

    /// `polygon` cut by the line through `a` and `b`: the part on its left
    /// and the part on its right, each convex.
    fn split(polygon: &[Point], a: Point, b: Point) -> [Vec<Point>; 2] {
        let side = |p: Point| {
            f64::from(b.x - a.x) * f64::from(p.y - a.y)
                - f64::from(b.y - a.y) * f64::from(p.x - a.x)
        };
        let mut halves = [Vec::new(), Vec::new()];
        let n = polygon.len();
        for i in 0..n {
            let (p, q) = (polygon[i], polygon[(i + 1) % n]);
            let (sp, sq) = (side(p), side(q));
            if sp >= 0.0 {
                halves[0].push(p);
            }
            if sp <= 0.0 {
                halves[1].push(p);
            }
            if (sp > 0.0 && sq < 0.0) || (sp < 0.0 && sq > 0.0) {
                let t = (sp / (sp - sq)) as f32;
                let cut = Point::new(p.x + (q.x - p.x) * t, p.y + (q.y - p.y) * t);
                halves[0].push(cut);
                halves[1].push(cut);
            }
        }
        halves.map(|mut half| {
            if half.len() >= 3 && twice_area(&half) < 0.0 {
                half.reverse();
            }
            half
        })
    }

    /// A square cut in two by lines through sample positions, so that many
    /// samples lie exactly on the cut: every sample inside the square
    /// belongs to exactly one of the two pieces.
    #[test]
    fn every_sample_belongs_to_exactly_one_piece_of_a_split() {
        let square = square(0.0, 0.0, 8.0);
        let lattice: Vec<Point> = (0..8)
            .flat_map(|y| (0..8).map(move |x| (x, y)))
            .flat_map(|(x, y)| {
                SAMPLES
                    .iter()
                    .map(move |(sx, sy)| Point::new(x as f32 + sx, y as f32 + sy))
            })
            .collect();
        let mut seed = 0x9e37_79b9_u32;
        let mut next = move |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as usize % n
        };
        for _ in 0..200 {
            let (a, b) = (lattice[next(lattice.len())], lattice[next(lattice.len())]);
            if a == b {
                continue;
            }
            let [left, right] = split(&square, a, b);
            for p in &lattice {
                let count = [&left, &right]
                    .iter()
                    .filter(|piece| covers(piece, *p))
                    .count();
                assert_eq!(count, 1, "{p:?} with the cut through {a:?} and {b:?}");
            }
        }
    }
}
