//! Pure geometry shared by [`Cached`](crate::Cached) and
//! [`Pager`](crate::Pager): device-grid snapping, the composited transform,
//! cursor mapping and the per-frame record decisions. Nothing here touches a
//! renderer, so every rule has a unit test below.

use iced_animate::transform::{
    Affine, Homography, Matrix3d, Transform, TransformList, TransformOrigin,
};
use iced_core::{Point, Rectangle, Size, Transformation, Vector, mouse};

use crate::cached::PixelSnap;
use crate::filter::FilterQuality;

/// Scales closer to 0 than this are treated as 0: a morph frame that small
/// shows nothing.
pub(crate) const SCALE_EPS: f32 = 1e-4;

/// How far, in device pixels, a map may stray anywhere over the content it
/// places from a simpler map and still be treated as that map — drawn live
/// through iced's own transformations, snapped, sampled with the nearest
/// texel, or opened an overlay at its translation.
///
/// A tolerance on the *coefficients* would be wrong: a skew of 0.000 09 is
/// tiny as a number and moves the bottom of a 16 000 px layer by 1.44 px.
/// Measured over the content, in pixels, it is a picture that cannot be told
/// apart: a sixty-fourth of a pixel moves no edge by a level of 8-bit
/// coverage that rounds differently more than rarely.
const NEGLIGIBLE: f32 = 1.0 / 64.0;

/// Whether `simpler` can stand in for `map` over `extent` at `scale` device
/// pixels per unit: see [`NEGLIGIBLE`].
fn negligibly_different(map: Affine, simpler: Affine, extent: Rectangle, scale: f32) -> bool {
    // An infinite deviation (maps that cannot be compared), or a NaN product,
    // compares false: never close.
    map.deviation_from(simpler, extent) * scale <= NEGLIGIBLE
}

/// Whether `map` keeps the content's edges horizontal and vertical to within
/// [`NEGLIGIBLE`] over `extent`: its cross terms dropped about the extent's
/// centre move nothing visibly.
pub(crate) fn nearly_axis_aligned(map: Affine, extent: Rectangle, scale: f32) -> bool {
    let [_, b, c, _, _, _] = map.to_array();
    negligible_linear([[0.0, c], [b, 0.0]], extent, scale)
}

/// Whether `map` only moves the content, to within [`NEGLIGIBLE`] over
/// `extent`.
pub(crate) fn nearly_translation(map: Affine, extent: Rectangle, scale: f32) -> bool {
    let [a, b, c, d, _, _] = map.to_array();
    negligible_linear([[a - 1.0, c], [b, d - 1.0]], extent, scale)
}

/// Whether two maps that agree at `extent`'s centre and differ by the linear
/// map `difference` (rows: `x`, `y`) stay within [`NEGLIGIBLE`] of each
/// other over `extent` at `scale` device pixels per unit: the farthest a
/// corner moves, about the centre, in `f64`.
///
/// Measured on the difference itself, not by mapping both maps' corners:
/// far from the origin (a layer `1e31` wide) `f32` corners lose every
/// pixel to rounding, and a plain scale would read as visibly skewed.
fn negligible_linear(difference: [[f32; 2]; 2], extent: Rectangle, scale: f32) -> bool {
    let half = [
        f64::from(extent.width) * 0.5,
        f64::from(extent.height) * 0.5,
    ];
    // An exact zero moves nothing over any extent, an infinite one too.
    let term = |coefficient: f32, half: f64| {
        if coefficient == 0.0 {
            0.0
        } else {
            f64::from(coefficient) * half
        }
    };
    // The corners about the centre come in opposite pairs: two to measure.
    let moved = |sign: f64| {
        let row = |[x, y]: [f32; 2]| term(x, half[0]) + sign * term(y, half[1]);
        row(difference[0]).hypot(row(difference[1]))
    };
    // An infinite or NaN deviation compares false: never close (not
    // `f64::max`, which would drop a NaN).
    [moved(1.0), moved(-1.0)]
        .iter()
        .all(|farthest| farthest * f64::from(scale) <= f64::from(NEGLIGIBLE))
}

/// The iced transformation that draws `map` over `extent` to within
/// [`NEGLIGIBLE`], or `None` when the closest one it can express
/// ([`closest_transformation`]) is visibly different.
pub(crate) fn expressible(map: Affine, extent: Rectangle, scale: f32) -> Option<Transformation> {
    let closest = closest_transformation(map, extent)?;
    negligibly_different(map, Affine::from(closest), extent, scale).then_some(closest)
}

/// The affine map `map` can be drawn as over `extent` at `scale` device
/// pixels per unit: itself when it is affine; under perspective, its affine
/// approximation when that strays by at most [`NEGLIGIBLE`] anywhere over
/// the content (by a rigorous bound, so a borderline map keeps the exact
/// projective path); otherwise `None`, and the composite is drawn
/// projectively.
pub(crate) fn nearly_affine(map: Homography, extent: Rectangle, scale: f32) -> Option<Affine> {
    if let Some(affine) = map.to_affine() {
        return Some(affine);
    }
    let (affine, bound) = map.affine_approximation(extent);
    // An infinite or NaN bound compares false: never close.
    (bound * scale <= NEGLIGIBLE).then_some(affine)
}

/// The linear map a small neighbourhood of `point` goes through under
/// `map`, as an [`Affine`] with no translation: what every
/// one-device-pixel ramp is measured with per pixel under perspective.
pub(crate) fn jacobian(map: Homography, point: Point) -> Affine {
    let [a, b, c, d] = map.jacobian_at(point);
    Affine::new(a, b, c, d, 0.0, 0.0)
}

/// [`map_cursor`] through a map that may need perspective: back through its
/// inverse, and [`mouse::Cursor::Unavailable`] where the point under the
/// cursor lies behind the eye, as where the map has no inverse. An affine
/// map takes [`map_cursor`] itself.
pub(crate) fn map_cursor_through(cursor: mouse::Cursor, map: Homography) -> mouse::Cursor {
    if let Some(affine) = map.to_affine() {
        return map_cursor(cursor, affine);
    }
    let Some(inverse) = map.inverse() else {
        return mouse::Cursor::Unavailable;
    };
    let back = |point| inverse.map_point(point);
    match cursor {
        mouse::Cursor::Available(p) => {
            back(p).map_or(mouse::Cursor::Unavailable, mouse::Cursor::Available)
        }
        mouse::Cursor::Levitating(p) => {
            back(p).map_or(mouse::Cursor::Unavailable, mouse::Cursor::Levitating)
        }
        mouse::Cursor::Unavailable => mouse::Cursor::Unavailable,
    }
}

/// [`composite_clip`] for a quad drawn through perspective: the bounds of
/// the part in front of the eye, grown for the edge ramp, within
/// `viewport`. `None` when nothing finite is in front of the eye.
#[cfg(test)]
pub(crate) fn projective_clip(
    map: Homography,
    rect: Rectangle,
    viewport: &Rectangle,
) -> Option<Rectangle> {
    map.map_bounds(rect)?.expand(1.0).intersection(viewport)
}

/// Rounds a logical coordinate onto the device-pixel grid of `scale`.
pub(crate) fn snap_to_grid(value: f32, scale: f32) -> f32 {
    (value * scale).round() / scale
}

/// Linear interpolation: `from` at `t = 0`, `to` at `t = 1`.
pub(crate) fn lerp(from: f32, to: f32, t: f32) -> f32 {
    from + (to - from) * t
}

/// The map a `Cached` composites under: its translation, then its scale
/// and its transform list about the transform origin.
///
/// This is CSS's current transformation matrix with the `translate` and
/// `scale` properties in front of `transform`: `translate · T(origin) ·
/// scale · list · T(−origin)`, the origin resolved against `bounds` and the
/// list's percentages against its size. A raw scale would be relative to
/// the window origin and slide the image toward the top-left corner. With
/// no list and the default origin this is a translation and a scale about
/// the centre of `bounds`.
pub(crate) fn effective_transform(
    offset: Vector,
    factor: f32,
    list: &TransformList,
    origin: &TransformOrigin,
    bounds: Rectangle,
) -> Transform {
    let translation = Affine::with_translation(offset);
    // Exactly one, not nearly: a scale a hair off one is still a scale, and
    // whether it is visible is for the callers to measure over the content.
    let scaled = factor != 1.0;

    if !scaled && list.is_none() {
        return translation.into();
    }

    let centre = origin.resolve(bounds);
    // A 2D list keeps 2D arithmetic, exactly as before 3D existed. The
    // origin's depth cancels there: a 2D map leaves depth alone.
    if let Some(list) = list.to_affine(bounds.size()) {
        let scale = if scaled {
            Affine::with_scale(factor, factor)
        } else {
            Affine::IDENTITY
        };
        return (translation * (scale * list).around(centre)).into();
    }
    let local = Matrix3d::with_scale(factor, factor, 1.0) * list.to_matrix(bounds.size());
    (Matrix3d::from(translation) * local.around([centre.x, centre.y, origin.z.to_px()])).into()
}

/// Adjusts `user_transform` so that `origin` (the texture's top-left in
/// layout space) lands on an integer device pixel, keeping its linear part.
/// The whole texel grid then sits on the device grid and the resting frame
/// samples at integer phase — when the linear part is a positive scale.
/// Under a rotation or a skew no translation puts the grid on the device's;
/// callers do not snap those.
pub(crate) fn snap_transform(user_transform: Affine, origin: Point, scale: f32) -> Affine {
    let moved = user_transform.map_point(origin);
    let snapped = Vector::new(
        snap_to_grid(moved.x, scale) - moved.x,
        snap_to_grid(moved.y, scale) - moved.y,
    );
    // An origin mapped past `f32` has no grid to land on.
    if !(snapped.x.is_finite() && snapped.y.is_finite()) {
        return user_transform;
    }
    Affine::with_translation(snapped) * user_transform
}

/// Maps a cursor from the enclosing layout space into the content's
/// untransformed space, through the inverse of `transform`. A map with no
/// inverse — a scale too close to zero, a skew that flattens the content —
/// leaves nothing to point at: the cursor becomes
/// [`mouse::Cursor::Unavailable`] rather than NaN.
pub(crate) fn map_cursor(cursor: mouse::Cursor, transform: Affine) -> mouse::Cursor {
    let Some(inverse) = transform.inverse() else {
        return mouse::Cursor::Unavailable;
    };

    match cursor {
        mouse::Cursor::Available(p) => mouse::Cursor::Available(inverse.map_point(p)),
        mouse::Cursor::Levitating(p) => mouse::Cursor::Levitating(inverse.map_point(p)),
        mouse::Cursor::Unavailable => mouse::Cursor::Unavailable,
    }
}

/// The closest map iced's own [`Transformation`] can express to
/// `transform`, about `bounds`: the same image of the centre of `bounds`
/// and the same area, so a uniform scale of `sqrt(|det|)`. Exact for a
/// translation and a positive uniform scale; for anything else it is the
/// stand-in content too large for a texture is drawn under.
///
/// Computed in `f64`: the area of `scale(1e20, 2e20)` overflows `f32` though
/// its root does not. `None` when no finite transformation results — the
/// map, or where it puts the centre, is past what `f32` holds — since
/// nothing non-finite may reach a renderer.
pub(crate) fn closest_transformation(
    transform: Affine,
    bounds: Rectangle,
) -> Option<Transformation> {
    if let Some(exact) = transform.to_transformation() {
        return Some(exact);
    }
    let [xx, yx, xy, yy, _, _] = transform.to_array().map(f64::from);
    let factor = (xx * yy - yx * xy).abs().sqrt();
    let centre = bounds.center();
    let target = transform.map_point(centre);
    let offset = |to: f32, from: f32| (f64::from(to) - factor * f64::from(from)) as f32;
    let (factor, x, y) = (
        factor as f32,
        offset(target.x, centre.x),
        offset(target.y, centre.y),
    );

    [factor, x, y]
        .iter()
        .all(|value| value.is_finite())
        .then(|| Transformation::translate(x, y) * Transformation::scale(factor))
}

/// Whether every field of `rect` is a finite number: what a renderer is
/// handed must be.
pub(crate) fn is_finite(rect: Rectangle) -> bool {
    [rect.x, rect.y, rect.width, rect.height]
        .iter()
        .all(|value| value.is_finite())
}

/// Device pixels per local unit across a vertical edge and across a
/// horizontal one, for `to_local`, a map from device pixels to the local
/// units a composite's content is laid out in.
///
/// The local x coordinate changes by `|row 0|` per device pixel along its
/// steepest direction, which is the direction across a vertical edge; its
/// reciprocal is how many device pixels one local unit spans there. Both
/// backends ramp a composite's edges and corners across one device pixel by
/// these, under any rotation, skew or scale.
pub(crate) fn edge_scale(to_local: Affine) -> (f32, f32) {
    let [a, b, c, d, _, _] = to_local.to_array();
    let across = |x: f32, y: f32| {
        let length = x.hypot(y);
        if length > 0.0 { 1.0 / length } else { 0.0 }
    };
    (across(a, c), across(b, d))
}

/// Coverage of a rounded rectangle at `point`: `1` well inside, `0` well
/// outside, and a ramp one **device** pixel wide across the edge.
///
/// `point`, `size` and `radii` are in the rectangle's own units, and
/// `from_device` maps device pixels into them; only its linear part, the
/// Jacobian `J`, is read. Every distance is measured **on screen**, so the
/// ramp is one device pixel wide on every side, at every vertex and around
/// every arc, however the shape is stretched, skewed or turned:
///
/// * inside, the distance is the largest of the four sides' signed
///   distances, each turned into device pixels along its own normal —
///   exact for any affine map, where choosing the side nearest in the
///   shape's own units would pick the wrong one under a stretch;
/// * outside, it is the distance on screen to the nearest point of the
///   box, a side or a vertex, measured through `J⁻¹`;
/// * an arc's distance is turned into device pixels along the arc's own
///   normal, `d / |Jᵀn|`: exact for the circle a uniform map keeps, and
///   first order for the ellipse a stretch makes of it.
///
/// Only the Jacobian at the pixel is needed, so the same arithmetic holds
/// per pixel under a projective map.
///
/// The ramp is the point. A hard inside/outside test would stair-step every
/// arc, and the two backends would stair-step it differently. Signed
/// distance gives an edge that reads the same on both and survives being
/// scaled up. The shader's `coverage` is the same arithmetic; keep the two
/// in step.
///
/// `radii` is iced's own corner order: top-left, top-right, bottom-right,
/// bottom-left. Each corner is cut across its own full extent, not just
/// the quadrant it names: a top-left radius the whole width of the
/// rectangle, with a square top-right corner, curves along the entire top
/// edge, as CSS draws it. Radii that would make two arcs on one side overlap are
/// scaled down together, as CSS does, so the shape degenerates to a capsule
/// rather than folding inside out.
/// Only the software path computes coverage in Rust: the wgpu composite
/// masks in its own shader, so a wgpu-only build has no caller for this.
#[cfg(any(feature = "tiny-skia", test))]
pub(crate) fn rounded_coverage(
    point: Point,
    size: Size,
    radii: [f32; 4],
    from_device: Affine,
) -> f32 {
    let (width, height) = (size.width, size.height);
    let [top_left, top_right, bottom_right, bottom_left] = clamp_radii(size, radii);
    let (x, y) = (point.x, point.y);
    // x' = xx·x + xy·y, y' = yx·x + yy·y, device to shape.
    let [xx, yx, xy, yy, _, _] = from_device.to_array();
    let determinant = xx * yy - yx * xy;
    if determinant == 0.0 || !determinant.is_finite() {
        return 0.0;
    }

    // Shape units per device pixel across a vertical side and across a
    // horizontal one: the length of `Jᵀ` times each side's normal.
    let across_x = xx.hypot(xy);
    let across_y = yx.hypot(yy);
    let inside = (-x / across_x)
        .max((x - width) / across_x)
        .max(-y / across_y)
        .max((y - height) / across_y);

    let mut distance = if inside <= 0.0 {
        inside
    } else {
        // A vector in the shape's units, on screen.
        let on_screen = |dx: f32, dy: f32| {
            (
                (yy * dx - xy * dy) / determinant,
                (-yx * dx + xx * dy) / determinant,
            )
        };
        let corners = [(0.0, 0.0), (width, 0.0), (width, height), (0.0, height)];
        (0..4)
            .map(|i| {
                let (from, to) = (corners[i], corners[(i + 1) % 4]);
                let side = on_screen(to.0 - from.0, to.1 - from.1);
                let away = on_screen(x - from.0, y - from.1);
                // Along the side's unit direction over its length: its
                // squared length overflows past 1.8e19 (so it is never squared).
                let length = side.0.hypot(side.1);
                let along = if length > 0.0 {
                    ((away.0 * (side.0 / length) + away.1 * (side.1 / length)) / length)
                        .clamp(0.0, 1.0)
                } else {
                    0.0
                };
                (away.0 - along * side.0).hypot(away.1 - along * side.1)
            })
            .fold(f32::INFINITY, f32::min)
    };

    // Each arc cuts only the square between its corner and its centre;
    // there the rounded shape's edge is the circle. Clamped radii never
    // overlap along one side, so taking the farthest of these distances is
    // the intersection of every cut.
    let corners = [
        (top_left, top_left, top_left, x < top_left && y < top_left),
        (
            top_right,
            width - top_right,
            top_right,
            x > width - top_right && y < top_right,
        ),
        (
            bottom_right,
            width - bottom_right,
            height - bottom_right,
            x > width - bottom_right && y > height - bottom_right,
        ),
        (
            bottom_left,
            bottom_left,
            height - bottom_left,
            x < bottom_left && y > height - bottom_left,
        ),
    ];

    for (radius, centre_x, centre_y, within) in corners {
        if radius > 0.0 && within {
            let (away_x, away_y) = (x - centre_x, y - centre_y);
            let reach = away_x.hypot(away_y);
            if reach > 0.0 {
                let (nx, ny) = (away_x / reach, away_y / reach);
                let per_pixel = (xx * nx + yx * ny).hypot(xy * nx + yy * ny);
                distance = distance.max((reach - radius) / per_pixel);
            }
        }
    }

    (0.5 - distance).clamp(0.0, 1.0)
}

/// Where `content` sits inside `bounds`, the padded rectangle drawn around
/// it, as an offset from `bounds`' origin and the content's own size.
///
/// Both backends cut a composite's corners on this rectangle rather than on
/// the padded one. Growing the radii by the padding and rounding `bounds`
/// instead is not the same cut: that arc is the content's arc offset
/// outwards, which passes up to `padding` outside the content's corner and
/// keeps pixels the requested radius should remove. The padding is only
/// margin for the filter, so masking it away costs nothing visible.
/// Only the wgpu composite masks by it; the software resample cuts on the
/// content rectangle itself.
#[cfg(feature = "wgpu")]
pub(crate) fn content_shape(bounds: Rectangle, content: Rectangle) -> Rectangle {
    Rectangle {
        x: content.x - bounds.x,
        y: content.y - bounds.y,
        width: content.width,
        height: content.height,
    }
}

/// Scales `radii` down together until no two on the same side exceed it.
///
/// Both backends clamp through this: the software mask per pixel, the wgpu
/// composite once per instance before upload, so a radius too large for
/// its rectangle draws the same capsule on either.
///
/// An infinite radius is the limit of a huge one, as CSS takes it: the
/// scale shrinks as `1 / R`, so each finite radius goes to 0 and each
/// infinite one to the smallest, over the sides it meets, of the side's
/// length over the infinite radii on it — every radius infinite is a
/// capsule. NaN and
/// negative radii are 0.
pub(crate) fn clamp_radii(size: Size, radii: [f32; 4]) -> [f32; 4] {
    let radii = radii.map(|radius| radius.max(0.0));
    let [top_left, top_right, bottom_right, bottom_left] = radii;

    if radii.contains(&f32::INFINITY) {
        let side = |length: f32, first: f32, second: f32| {
            let n = u8::from(first == f32::INFINITY) + u8::from(second == f32::INFINITY);
            if n > 0 {
                f64::from(length) / f64::from(n)
            } else {
                f64::INFINITY
            }
        };
        let largest = side(size.width, top_left, top_right)
            .min(side(size.width, bottom_left, bottom_right))
            .min(side(size.height, top_left, bottom_left))
            .min(side(size.height, top_right, bottom_right)) as f32;
        return radii.map(|radius| {
            if radius == f32::INFINITY {
                largest
            } else {
                0.0
            }
        });
    }

    // In `f64`, where two `f32` radii cannot sum past the range (`f32::MAX +
    // f32::MAX` would overflow, the scale become zero and the corners
    // square).
    let limit = |available: f32, first: f32, second: f32| {
        let wanted = f64::from(first) + f64::from(second);
        let available = f64::from(available);
        if wanted > available {
            available / wanted
        } else {
            1.0
        }
    };

    let scale = limit(size.width, top_left, top_right)
        .min(limit(size.width, bottom_left, bottom_right))
        .min(limit(size.height, top_left, bottom_left))
        .min(limit(size.height, top_right, bottom_right));

    radii.map(|radius| (f64::from(radius) * scale) as f32)
}

/// Whether `point` lies inside `bounds` with rounded corner `radii`
/// (`[top_left, top_right, bottom_right, bottom_left]`), normalised per CSS
/// Backgrounds 3 via [`clamp_radii`].
pub(crate) fn point_in_rounded_rect(point: Point, bounds: Rectangle, radii: [f32; 4]) -> bool {
    if !bounds.contains(point) {
        return false;
    }
    if radii == [0.0; 4] {
        return true;
    }
    let radii = clamp_radii(bounds.size(), radii);
    if radii == [0.0; 4] {
        return true;
    }
    let left = f64::from(point.x) - f64::from(bounds.x);
    let top = f64::from(point.y) - f64::from(bounds.y);
    let right = f64::from(bounds.width) - left;
    let bottom = f64::from(bounds.height) - top;
    [(left, top), (right, top), (right, bottom), (left, bottom)]
        .into_iter()
        .zip(radii.map(f64::from))
        .all(|((x, y), r)| x >= r || y >= r || (r - x).hypot(r - y) <= r)
}

/// Corner radii `[rx, ry]` per corner, top-left, top-right, bottom-right,
/// bottom-left: CSS `border-radius` with elliptical corners
/// ([`iced_animate::Corners::radii`]).
pub(crate) type Radii = [[f32; 2]; 4];

/// The radii as circles, when every corner is one (`rx == ry`, a NaN or
/// negative radius taken as 0): such corners go through the circular
/// functions ([`clamp_radii`], [`rounded_coverage`],
/// [`point_in_rounded_rect`]) bit for bit.
pub(crate) fn circular(radii: Radii) -> Option<[f32; 4]> {
    let radii = radii.map(|[x, y]| [x.max(0.0), y.max(0.0)]);
    radii
        .iter()
        .all(|[x, y]| x == y)
        .then(|| radii.map(|[x, _]| x))
}

/// Whether `radii` round any corner at all: a corner needs both radii
/// above zero (CSS: either one zero makes it square).
pub(crate) fn rounds(radii: Radii) -> bool {
    radii.iter().any(|[x, y]| *x > 0.0 && *y > 0.0)
}

/// [`clamp_radii`] for elliptical corners (CSS Backgrounds 3,
/// "Overlapping Curves"): the horizontal radii share the top and bottom
/// sides, the vertical ones the left and right sides, and every radius is
/// scaled by the same factor. A corner with either radius zero is square.
/// Circular corners take [`clamp_radii`] itself.
pub(crate) fn clamp_corners(size: Size, radii: Radii) -> Radii {
    if let Some(circles) = circular(radii) {
        return clamp_radii(size, circles).map(|radius| [radius, radius]);
    }
    let square = |radii: Radii| {
        radii.map(|[x, y]| {
            if x > 0.0 && y > 0.0 {
                [x, y]
            } else {
                [0.0, 0.0]
            }
        })
    };
    let radii = square(radii.map(|[x, y]| [x.max(0.0), y.max(0.0)]));
    let [top_left, top_right, bottom_right, bottom_left] = radii;
    // Each side with the two radii along it.
    let sides = [
        (size.width, top_left[0], top_right[0]),
        (size.width, bottom_left[0], bottom_right[0]),
        (size.height, top_left[1], bottom_left[1]),
        (size.height, top_right[1], bottom_right[1]),
    ];
    if radii
        .iter()
        .flatten()
        .any(|radius| *radius == f32::INFINITY)
    {
        // The limit of a huge radius, as `clamp_radii` takes it.
        let largest = sides
            .iter()
            .map(|&(length, first, second)| {
                let n = u8::from(first == f32::INFINITY) + u8::from(second == f32::INFINITY);
                if n > 0 {
                    f64::from(length) / f64::from(n)
                } else {
                    f64::INFINITY
                }
            })
            .fold(f64::INFINITY, f64::min) as f32;
        return square(radii.map(|pair| {
            pair.map(|radius| {
                if radius == f32::INFINITY {
                    largest
                } else {
                    0.0
                }
            })
        }));
    }
    // In `f64`, as `clamp_radii`.
    let scale = sides
        .iter()
        .map(|&(available, first, second)| {
            let wanted = f64::from(first) + f64::from(second);
            let available = f64::from(available);
            if wanted > available {
                available / wanted
            } else {
                1.0
            }
        })
        .fold(1.0, f64::min);
    radii.map(|pair| pair.map(|radius| (f64::from(radius) * scale) as f32))
}

/// [`rounded_coverage`] for elliptical corners: an arc's distance is the
/// ellipse's implicit distance `(|q| − 1) / |∇|q||`, `q` the point over the
/// radii from the centre, measured on screen along the gradient as the
/// circle's is. Circular corners take [`rounded_coverage`] itself, bit for
/// bit. The shader's `coverage` is the same arithmetic; keep the two in
/// step.
#[cfg(any(feature = "tiny-skia", test))]
pub(crate) fn rounded_coverage_corners(
    point: Point,
    size: Size,
    radii: Radii,
    from_device: Affine,
) -> f32 {
    if let Some(circles) = circular(radii) {
        return rounded_coverage(point, size, circles, from_device);
    }
    let [xx, yx, xy, yy, _, _] = from_device.to_array();
    let determinant = xx * yy - yx * xy;
    if determinant == 0.0 || !determinant.is_finite() {
        return 0.0;
    }
    // The straight sides alone: the circular coverage with square corners,
    // turned back into its distance.
    let sides = rounded_coverage(point, size, [0.0; 4], from_device);
    let mut distance = 0.5 - sides;
    let (width, height) = (size.width, size.height);
    let (x, y) = (point.x, point.y);
    let [top_left, top_right, bottom_right, bottom_left] = clamp_corners(size, radii);
    // Each corner, its arc's centre, and whether the point is in the box
    // between the two.
    let corners = [
        (
            top_left,
            top_left[0],
            top_left[1],
            x < top_left[0] && y < top_left[1],
        ),
        (
            top_right,
            width - top_right[0],
            top_right[1],
            x > width - top_right[0] && y < top_right[1],
        ),
        (
            bottom_right,
            width - bottom_right[0],
            height - bottom_right[1],
            x > width - bottom_right[0] && y > height - bottom_right[1],
        ),
        (
            bottom_left,
            bottom_left[0],
            height - bottom_left[1],
            x < bottom_left[0] && y > height - bottom_left[1],
        ),
    ];
    for ([rx, ry], centre_x, centre_y, within) in corners {
        if rx > 0.0 && ry > 0.0 && within {
            let (qx, qy) = ((x - centre_x) / rx, (y - centre_y) / ry);
            let reach = qx.hypot(qy);
            if reach > 0.0 {
                // `∇|q|` in the shape's units.
                let (gx, gy) = (qx / reach / rx, qy / reach / ry);
                let gradient = gx.hypot(gy);
                let (nx, ny) = (gx / gradient, gy / gradient);
                let per_pixel = (xx * nx + yx * ny).hypot(xy * nx + yy * ny);
                distance = distance.max((reach - 1.0) / gradient / per_pixel);
            }
        }
    }
    (0.5 - distance).clamp(0.0, 1.0)
}

/// [`point_in_rounded_rect`] for elliptical corners. Circular corners take
/// [`point_in_rounded_rect`] itself.
pub(crate) fn point_in_corners(point: Point, bounds: Rectangle, radii: Radii) -> bool {
    if let Some(circles) = circular(radii) {
        return point_in_rounded_rect(point, bounds, circles);
    }
    if !bounds.contains(point) {
        return false;
    }
    let radii = clamp_corners(bounds.size(), radii);
    let left = f64::from(point.x) - f64::from(bounds.x);
    let top = f64::from(point.y) - f64::from(bounds.y);
    let right = f64::from(bounds.width) - left;
    let bottom = f64::from(bounds.height) - top;
    [(left, top), (right, top), (right, bottom), (left, bottom)]
        .into_iter()
        .zip(radii.map(|pair| pair.map(f64::from)))
        .all(|((x, y), [rx, ry])| {
            rx == 0.0
                || ry == 0.0
                || x >= rx
                || y >= ry
                || ((rx - x) / rx).hypot((ry - y) / ry) <= 1.0
        })
}

/// Where and how large a texture is recorded and composited.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct CompositeGeometry {
    /// Texture size in physical pixels.
    pub physical: Size<u32>,
    /// Scale used while recording (`device_scale * supersample`).
    pub texture_scale: f32,
    /// Where the (padded) texture is composited, in layout coordinates,
    /// before the user transform. Its origin is also the point the record
    /// translates by, so texture and viewport always agree.
    pub cache_bounds: Rectangle,
    /// Where the content itself lands inside that: `inset_x`/`inset_y` in from
    /// the texture's origin, at the layout's own size. A warp is defined on
    /// this rectangle, not on the padded one.
    pub content_bounds: Rectangle,
    /// How far, in layout units, the content's left edge lands inside the
    /// texture: `bleed + overflow.left` made a whole number of texels, so a
    /// texture at rest at a fractional device scale still lies on the device
    /// grid.
    pub inset_x: f32,
    /// How far, in layout units, the content's top edge lands inside the
    /// texture: `bleed + overflow.top` made a whole number of texels.
    pub inset_y: f32,
}

impl CompositeGeometry {
    pub(crate) fn hash_canonical(&self, hasher: &mut impl std::hash::Hasher) {
        use std::hash::Hash;
        (self.physical.width, self.physical.height).hash(hasher);
        crate::node::hash_f32(self.texture_scale, hasher);
        crate::node::hash_rect(self.cache_bounds, hasher);
        crate::node::hash_rect(self.content_bounds, hasher);
        crate::node::hash_f32(self.inset_x, hasher);
        crate::node::hash_f32(self.inset_y, hasher);
    }
}

/// Sizes the texture for `bounds` padded by `bleed` logical pixels on every
/// side (so bilinear filtering at the edges does not clip anti-aliased
/// pixels).
///
/// `layout_anchor` is the part of `bounds`' origin that nothing is animating —
/// where the layout would put this texture if every track were at rest.
/// [`PixelSnap::LayoutOnly`] passes one; the anchor is snapped to the device
/// grid and however far `bounds` has since travelled from it is carried on top
/// at whatever sub-pixel phase the frame asks for. That is the whole of the
/// tier: standing still is crisp, and being carried by an animating ancestor
/// is smooth, without a frame in which the two disagree. `None` leaves the
/// origin exactly where the layout put it.
#[cfg(test)]
pub(crate) fn composite_geometry(
    bleed: u32,
    bounds: Rectangle,
    scale: f32,
    supersample: f32,
    layout_anchor: Option<Point>,
) -> CompositeGeometry {
    composite_geometry_with_overflow(
        bleed,
        iced_core::Padding::ZERO,
        bounds,
        scale,
        supersample,
        layout_anchor,
    )
}

/// Sizes the texture for `bounds` padded by `bleed` plus host-declared
/// `overflow` logical pixels on each side while keeping `content_bounds` equal
/// to the layout box (at its snapped origin).
pub(crate) fn composite_geometry_with_overflow(
    bleed: u32,
    overflow: iced_core::Padding,
    bounds: Rectangle,
    scale: f32,
    supersample: f32,
    layout_anchor: Option<Point>,
) -> CompositeGeometry {
    // A renderer that reports no usable scale (zero, negative, NaN) records
    // at 1:1 rather than producing an empty or infinite texture.
    let scale = if scale > 0.0 && scale.is_finite() {
        scale
    } else {
        1.0
    };

    let (origin_x, origin_y) = match layout_anchor {
        Some(anchor) => (
            snap_to_grid(anchor.x, scale) + (bounds.x - anchor.x),
            snap_to_grid(anchor.y, scale) + (bounds.y - anchor.y),
        ),
        None => (bounds.x, bounds.y),
    };

    // The layer's own resolution, whatever its extent: a tiled layer
    // addresses a window of this grid around what is in view
    // (`node::addressed`), so content far away never lowers the resolution
    // of what is near.
    let texture_scale = scale * supersample;
    let pad_inset = |extra: f32| {
        let extra = if extra.is_finite() && extra > 0.0 {
            extra.min(crate::node::MAX_INK_OVERFLOW)
        } else {
            0.0
        };
        if extra == 0.0 {
            return bleed_inset(bleed, texture_scale);
        }
        let total = bleed as f32 + extra;
        let texels = (total * texture_scale).ceil();
        let inset = texels / texture_scale;
        if inset.is_finite() && texels > 0.0 {
            inset
        } else {
            total
        }
    };
    let inset_x = pad_inset(overflow.left);
    let inset_y = pad_inset(overflow.top);
    let inset_right = pad_inset(overflow.right);
    let inset_bottom = pad_inset(overflow.bottom);
    // Finite, whatever the layout says (an infinite extent records as the
    // largest finite one).
    let padded = Size::new(
        (bounds.width.ceil().max(1.0) + inset_x + inset_right).min(f32::MAX),
        (bounds.height.ceil().max(1.0) + inset_y + inset_bottom).min(f32::MAX),
    );
    // Whole texels, rounded as ever; in `f64` past `f32`'s range. A count
    // past `u32` saturates `physical` only: such a layer is tiled, and its
    // extent is kept whole.
    let texels = |length: f32| {
        let texels = length * texture_scale;
        if texels.is_finite() {
            f64::from(texels.round().max(1.0))
        } else {
            (f64::from(length) * f64::from(texture_scale)).round()
        }
    };
    let length = |texels: f64| (texels / f64::from(texture_scale)).min(f64::from(f32::MAX)) as f32;
    let physical = Size::new(texels(padded.width) as u32, texels(padded.height) as u32);
    let cache_bounds = Rectangle {
        x: origin_x - inset_x,
        y: origin_y - inset_y,
        width: length(texels(padded.width)),
        height: length(texels(padded.height)),
    };

    let content_bounds = Rectangle {
        x: origin_x,
        y: origin_y,
        width: bounds.width,
        height: bounds.height,
    };

    CompositeGeometry {
        physical,
        texture_scale,
        cache_bounds,
        content_bounds,
        inset_x,
        inset_y,
    }
}

/// How far, in layout units, content padded by `bleed` logical pixels
/// lands inside a texture of `texture_scale` texels a unit: `bleed` made
/// whole texels, rounded up (at 1.25, 2 logical pixels are 2.5 texels: 3,
/// i.e. 2.4 logical), so the content's texel origin, and with an at-rest
/// texture (`supersample` 1) its device origin, is whole. At least `bleed`,
/// less than `bleed + 1 / texture_scale`; `bleed` for a scale that gives no
/// finite count.
pub(crate) fn bleed_inset(bleed: u32, texture_scale: f32) -> f32 {
    let texels = (bleed as f32 * texture_scale).ceil();
    let inset = texels / texture_scale;
    if inset.is_finite() && texels > 0.0 {
        inset
    } else {
        bleed as f32
    }
}

/// The most texels a layer's texel grid has along an axis: `2^24`, the
/// last integer `f32` counts exactly, so every texel index, tile edge and
/// window offset of a tiled layer is exact, and a grid of tiles of
/// [`TILE_TEXELS`](crate::node::TILE_TEXELS) has `2^14` cells a side — one
/// tile of the coarsest level over all of it.
pub(crate) const MAX_GRID_TEXELS: f32 = 16_777_216.0;

/// The texels per unit a grid over `extent` is addressed at, asked to be
/// `scale`: `scale`, or — past [`MAX_GRID_TEXELS`] along either axis —
/// as many as keep the grid that long, so it is recorded whole at a coarser
/// resolution rather than in part. Applied only to the window of a layer's
/// grid around what is in view (`node::addressed`, `node::surface_picture`):
/// coarser only when what is in view is itself that long. Never zero:
/// `extent` is finite.
pub(crate) fn addressable_scale(extent: Size, scale: f32) -> f32 {
    let longest = f64::from(extent.width.max(extent.height));
    let limit = f64::from(MAX_GRID_TEXELS);
    if f64::from(scale) * longest <= limit {
        return scale;
    }
    let mut fitted = (limit / longest) as f32;
    // Rounded to `f32`, it may land a hair above: step down until it fits.
    while f64::from(fitted) * longest > limit {
        fitted = f32::from_bits(fitted.to_bits() - 1);
    }
    fitted.max(f32::MIN_POSITIVE)
}

/// The texels of a grid over `extent` at `scale`, at least one a side:
/// whole texels, rounded as a texture is recorded, or with `cover` rounded
/// up, so that a grid made coarser by [`addressable_scale`] (whose texels
/// may span many units) still reaches the content's far edges.
pub(crate) fn grid_size(extent: Size, scale: f32, cover: bool) -> Size<u32> {
    let texels = |length: f32| {
        let texels = length * scale;
        if cover { texels.ceil() } else { texels.round() }.max(1.0) as u32
    };
    Size::new(texels(extent.width), texels(extent.height))
}

/// Whether the composited texel grid is snapped to the device grid this
/// frame.
///
/// [`FilterQuality::Snap`] wins over every [`PixelSnap`] policy: that tier is
/// defined as "no reconstruction", and the only way to have nothing to
/// reconstruct is to sit on the grid.
pub(crate) fn snap_decision(
    filter: FilterQuality,
    mode: PixelSnap,
    // A live scale or a live warp: either makes the composite something
    // other than a translation, and snapping its origin meaningless.
    has_live_transform: bool,
    translation_only: bool,
    at_rest: bool,
) -> bool {
    if filter.snaps() {
        return true;
    }

    match mode {
        PixelSnap::Always => true,
        PixelSnap::Never | PixelSnap::LayoutOnly => false,
        PixelSnap::Auto => !has_live_transform && translation_only && at_rest,
    }
}

/// Where a [`Pager`](crate::Pager) page's texture is composited, with `mode`
/// applied to its origin.
///
/// A slide is horizontal: `page.x` carries the motion and must stay
/// fractional, or the page steps by whole device pixels. `page.y` moves only
/// because the pager interpolates its height between the two pages and
/// centres each one in the result — a side effect of the transition, not the
/// motion the eye follows.
///
/// Snapping `y` buys a great deal: with one axis at integer phase the
/// composite shader collapses its separable 4×4 Catmull-Rom kernel from 16
/// texel loads to 8 (2×4) and stops resampling the page vertically, which is
/// the direction text can least afford to lose. `tests/sharpness_ab.rs` measures what giving that up costs
/// — the edge spread of a line of text roughly doubles for the length of the
/// slide. It is not free, though: the centring offset creeps by a fraction of
/// a device pixel per frame near the end of a slide, and rounding it turns
/// that creep into a staircase of whole-pixel steps. Sharp and stepping is the
/// trade this makes; [`PixelSnap::Never`] is the other side of it.
///
/// The pager's own origin is the *discrete* part of a page's position — it
/// jumps when the surrounding layout reshuffles — and the page's offset
/// inside the pager is the *smooth* part. Splitting those is what
/// [`PixelSnap::LayoutOnly`] adds on the horizontal axis.
///
/// Only sliding frames go through this: a resting page is drawn directly on
/// the device grid, with no texture and so nothing to resample.
#[cfg(any(test, feature = "internal-testing"))]
pub(crate) fn pager_page_bounds(
    filter: FilterQuality,
    mode: PixelSnap,
    page: Rectangle,
    pager: Rectangle,
    scale: f32,
) -> Rectangle {
    let snapped = |value: f32| snap_to_grid(value, scale);

    // `FilterQuality::Snap` overrides the policy, exactly as it does for
    // `Cached`: that tier is defined as having nothing to reconstruct.
    if filter.snaps() || mode == PixelSnap::Always {
        return Rectangle {
            x: snapped(page.x),
            y: snapped(page.y),
            ..page
        };
    }

    // The escape hatch: resample both axes and keep the page exactly where
    // the layout put it.
    if mode == PixelSnap::Never {
        return page;
    }

    // Both tiers snap the pager's own origin vertically and let the centring
    // offset ride on top of it fractionally. They differ on the horizontal
    // axis: `LayoutOnly` gives the slide the same treatment, so the resampling
    // phase varies only with the slide and the blur level cannot "breathe"
    // when the layout shifts mid-slide, where `Auto` leaves the layout
    // untouched.
    let x = if mode == PixelSnap::LayoutOnly {
        snapped(pager.x) + (page.x - pager.x)
    } else {
        page.x
    };

    Rectangle {
        x,
        y: snapped(page.y),
        ..page
    }
}

/// The supersample factor to record at this frame.
pub(crate) fn record_supersample(base: f32, supersample_in_motion: bool, at_rest: bool) -> f32 {
    if supersample_in_motion && !at_rest {
        base.max(1.5)
    } else {
        base
    }
}

/// The rectangle (in the enclosing layout space) a composite may paint: the
/// bounds of its transformed quad intersected with the parent's clip.
/// `None` when nothing is visible.
///
/// A rotated or skewed quad's edges are anti-aliased across one device
/// pixel on either side, so its bounds are grown by a logical pixel to
/// leave room for the outer half of that ramp. Any slant at all counts,
/// exactly: growing a clip costs nothing, cutting a ramp short shows.
/// `None` too when the map overflows `f32` on the quad: a non-finite clip
/// would pass `Rectangle::intersection`, whose `f32::max` drops a NaN.
pub(crate) fn composite_clip(
    cache_bounds: Rectangle,
    transform: Affine,
    viewport: &Rectangle,
) -> Option<Rectangle> {
    let bounds = transform.map_bounds(cache_bounds)?;
    let bounds = if transform.is_axis_aligned() {
        bounds
    } else {
        bounds.expand(1.0)
    };
    bounds.intersection(viewport)
}

/// Where a tile's texture, laid out at `bounds`, lies in the texel grid of
/// its layer, laid out at `layer` at `scale` texels per unit: the whole-texel
/// offset of its first texel, then the layer's size in texels — a fraction
/// at a coarser level of detail, whose texels need not divide the layer.
pub(crate) fn tile_window(bounds: Rectangle, layer: Rectangle, scale: f32) -> [f32; 4] {
    [
        ((bounds.x - layer.x) * scale).round(),
        ((bounds.y - layer.y) * scale).round(),
        layer.width * scale,
        layer.height * scale,
    ]
}

/// The shape a composite is cut to, independently of its texture: a union
/// of rectangles by their edges `[x0, y0, x1, y1]` in `f64`, in the space of
/// the composite's `bounds` — for a group surface, its layer's extent and
/// what its members paint past it (overflow is visible). Each rectangle's
/// edges ramp across one device pixel, as a quad's do, and the shape's
/// coverage is the largest of theirs. Where a composite has one, it
/// replaces the quad's own edge ramp, and its texture is read past the
/// layer's grid as it was recorded there (its gutter) rather than clamped
/// to the grid's edge: how far the texture reaches, and where its tiles
/// meet, then decide nothing a pixel shows.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Cut(std::sync::Arc<[[f64; 4]]>);

impl Cut {
    pub(crate) fn hash_canonical(&self, hasher: &mut impl std::hash::Hasher) {
        use std::hash::Hash;
        self.0.len().hash(hasher);
        for rect in self.0.iter() {
            for v in *rect {
                crate::node::hash_f64(v, hasher);
            }
        }
    }

    /// Inline capacity of the legacy GPU composite uniform, never a limit
    /// on painted geometry. Larger unions use an uncapped drawing route.
    pub(crate) const INLINE_RECTS: usize = 8;

    /// The union of `rects` (`[x0, y0, x1, y1]`), without those another
    /// holds. The entire union is retained; storage partitions never add
    /// painted area. `None` for an empty union, or one that is not finite.
    pub(crate) fn new(rects: impl IntoIterator<Item = [f64; 4]>) -> Option<Self> {
        let holds = |outer: &[f64; 4], inner: &[f64; 4]| {
            outer[0] <= inner[0]
                && outer[1] <= inner[1]
                && outer[2] >= inner[2]
                && outer[3] >= inner[3]
        };
        let mut kept: Vec<[f64; 4]> = Vec::new();
        for rect in rects {
            if !rect.iter().all(|edge| edge.is_finite()) || rect[0] > rect[2] || rect[1] > rect[3] {
                continue;
            }
            if kept.iter().any(|other| holds(other, &rect)) {
                continue;
            }
            kept.retain(|other| !holds(&rect, other));
            kept.push(rect);
        }
        (!kept.is_empty()).then(|| Self(kept.into()))
    }

    /// Its rectangles' edges, `[x0, y0, x1, y1]`.
    pub(crate) fn rects(&self) -> &[[f64; 4]] {
        &self.0
    }

    /// The edges of `rect`, exact in `f64`.
    pub(crate) fn edges_of(rect: Rectangle) -> [f64; 4] {
        let (x, y) = (f64::from(rect.x), f64::from(rect.y));
        [x, y, x + f64::from(rect.width), y + f64::from(rect.height)]
    }

    /// The same cut measured from `origin`, each edge held within `margin`
    /// of `near` (a rectangle measured from `origin`): an edge farther out
    /// lies past everything drawn near it, farther than any ramp reaches,
    /// and is cut there so that every number stays small (see
    /// `node::draw_tile`).
    pub(crate) fn moved(&self, origin: (f64, f64), near: [f64; 4], margin: f64) -> Option<Self> {
        let hold = |value: f64, low: f64, high: f64| value.clamp(low - margin, high + margin);
        Self::new(self.0.iter().map(|r| {
            [
                hold(r[0] - origin.0, near[0], near[2]),
                hold(r[1] - origin.1, near[1], near[3]),
                hold(r[2] - origin.0, near[0], near[2]),
                hold(r[3] - origin.1, near[1], near[3]),
            ]
        }))
    }

    /// Whether it is exactly `rect` alone: a cut that is the quad's own
    /// edges, which the quad's ramp already draws.
    pub(crate) fn is_just(&self, rect: Rectangle) -> bool {
        self.0.len() == 1 && self.0[0] == Self::edges_of(rect)
    }

    /// The coverage at `local` (local units), each rectangle's edges ramped
    /// across one device pixel by `edge` (device pixels per unit across the
    /// vertical edges and across the horizontal ones), the largest of them:
    /// the shader's `cut_coverage`, as the quad's own edge ramp is computed
    /// (`resample::Resample::edge_coverage`). Keep the three in step.
    #[cfg(any(feature = "tiny-skia", test))]
    pub(crate) fn coverage(&self, local: Point, edge: (f32, f32)) -> f32 {
        self.0.iter().fold(0.0_f32, |most, r| {
            let [x0, y0, x1, y1] = r.map(|value| value as f32);
            let inside_x = (local.x - x0).min(x1 - local.x) * edge.0;
            let inside_y = (local.y - y0).min(y1 - local.y) * edge.1;
            most.max((0.5 + inside_x).clamp(0.0, 1.0) * (0.5 + inside_y).clamp(0.0, 1.0))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Under any affine map the coverage is half a pixel minus the true
    /// signed distance on screen: to the nearer edge as drawn inside — not
    /// the edge nearer in layout units — and to the vertex itself outside a
    /// corner. Checked on a 4 × 40 box stretched ten times across and
    /// skewed, against distances measured on its parallelogram on screen.
    #[test]
    fn coverage_is_the_distance_on_screen_under_any_affine_map() {
        let size = Size::new(4.0, 40.0);
        let to_device = Affine::new(10.0, 0.0, 3.0, 1.0, 0.0, 0.0);
        let from_device = to_device.inverse().expect("invertible");
        let coverage = |device: Point| {
            rounded_coverage(from_device.map_point(device), size, [0.0; 4], from_device)
        };

        // The parallelogram on screen, and the outward unit normal of an
        // edge from `a` to `b`.
        let corner = |x: f32, y: f32| to_device.map_point(Point::new(x, y));
        let (top_left, top_right, bottom_left) =
            (corner(0.0, 0.0), corner(4.0, 0.0), corner(0.0, 40.0));
        let centre = corner(2.0, 20.0);
        let outward = |a: Point, b: Point| {
            let (dx, dy) = (b.x - a.x, b.y - a.y);
            let length = dx.hypot(dy);
            let (nx, ny) = (dy / length, -dx / length);
            let inward = nx * (centre.x - a.x) + ny * (centre.y - a.y) > 0.0;
            if inward { (-nx, -ny) } else { (nx, ny) }
        };
        let signed = |p: Point, a: Point, normal: (f32, f32)| {
            normal.0 * (p.x - a.x) + normal.1 * (p.y - a.y)
        };
        let top = outward(top_left, top_right);
        let left = outward(top_left, bottom_left);

        // Just inside the top-left vertex, where the slanted left edge is
        // far nearer in layout units than on screen.
        for p in [
            // Local (0.05, 0.1): the left edge is nearer in layout units,
            // the top edge on screen.
            Point::new(0.8, 0.1),
            Point::new(1.2, 0.3),
            Point::new(0.9, 0.6),
            Point::new(3.0, 0.2),
        ] {
            let expected =
                (0.5 - signed(p, top_left, top).max(signed(p, top_left, left))).clamp(0.0, 1.0);
            assert!(
                (coverage(p) - expected).abs() < 1e-3,
                "{p:?}: {} against {expected}",
                coverage(p)
            );
        }

        // Outside the vertex, in the cone between the two normals: the
        // distance is to the vertex itself.
        let (bx, by) = (top.0 + left.0, top.1 + left.1);
        let length = bx.hypot(by);
        let outside = Point::new(
            top_left.x + 0.3 * bx / length,
            top_left.y + 0.3 * by / length,
        );
        assert!(
            (coverage(outside) - 0.2).abs() < 1e-3,
            "{}",
            coverage(outside)
        );
    }

    /// A shape stretched ten times across ramps over one device pixel at its
    /// sides as well as at its top and bottom, and so does a skewed arc
    /// along its own normal.
    #[test]
    fn the_ramp_is_one_device_pixel_in_every_direction() {
        let size = Size::new(4.0, 40.0);
        // Device pixels to the shape's units: a tenth across, one down.
        let from_device = Affine::with_scale(0.1, 1.0);
        let at = |device_x: f32, device_y: f32| {
            rounded_coverage(
                from_device.map_point(Point::new(device_x, device_y)),
                size,
                [0.0; 4],
                from_device,
            )
        };
        // One and a half device pixels inside the left edge: solid.
        assert_eq!(at(1.5, 20.0), 1.0);
        // Straddling it: half.
        assert!((at(0.0, 20.0) - 0.5).abs() < 1e-4);
        assert!((at(20.0, 0.0) - 0.5).abs() < 1e-4);
        assert_eq!(at(20.0, 1.5), 1.0);

        // A circle of radius 10 drawn squashed to half its height: a quarter
        // of a device pixel above the top of the arc is half a unit out in
        // the circle's own units, and a quarter covered.
        let squash = Affine::with_scale(1.0, 2.0);
        let above = squash.map_point(Point::new(10.0, -0.25));
        let coverage = rounded_coverage(above, Size::new(20.0, 20.0), [10.0; 4], squash);
        assert!((coverage - 0.25).abs() < 1e-4, "{coverage}");
    }

    #[test]
    fn a_live_warp_suppresses_auto_snapping_like_a_live_scale() {
        // Auto snaps only a resting, translation-only composite.
        assert!(snap_decision(
            FilterQuality::Bilinear,
            PixelSnap::Auto,
            false,
            true,
            true
        ));
        // A live warp arrives through the same parameter as a live scale.
        assert!(!snap_decision(
            FilterQuality::Bilinear,
            PixelSnap::Auto,
            true,
            true,
            true
        ));
    }

    /// Corner order is iced's own: top-left, top-right, bottom-right,
    /// bottom-left. Getting it wrong rounds the wrong corner and nothing
    /// but a screenshot would say so.
    const CORNERS: [f32; 4] = [10.0, 0.0, 0.0, 0.0];

    #[test]
    fn a_zero_radius_covers_the_whole_rectangle() {
        let size = Size::new(40.0, 20.0);
        for point in [
            Point::new(0.5, 0.5),
            Point::new(39.5, 0.5),
            Point::new(39.5, 19.5),
            Point::new(0.5, 19.5),
            Point::new(20.0, 10.0),
        ] {
            assert_eq!(
                rounded_coverage(point, size, [0.0; 4], Affine::IDENTITY),
                1.0,
                "at {point:?}"
            );
        }
    }

    #[test]
    fn a_rounded_corner_is_empty_and_the_centre_is_full() {
        let size = Size::new(40.0, 40.0);
        let radii = [10.0; 4];

        // Well outside the arc, inside the bounding box.
        assert_eq!(
            rounded_coverage(Point::new(0.5, 0.5), size, radii, Affine::IDENTITY),
            0.0
        );
        assert_eq!(
            rounded_coverage(Point::new(39.5, 0.5), size, radii, Affine::IDENTITY),
            0.0
        );
        assert_eq!(
            rounded_coverage(Point::new(39.5, 39.5), size, radii, Affine::IDENTITY),
            0.0
        );
        assert_eq!(
            rounded_coverage(Point::new(0.5, 39.5), size, radii, Affine::IDENTITY),
            0.0
        );

        assert_eq!(
            rounded_coverage(Point::new(20.0, 20.0), size, radii, Affine::IDENTITY),
            1.0
        );
        // The middle of each edge is not cut by any corner.
        assert_eq!(
            rounded_coverage(Point::new(20.0, 0.5), size, radii, Affine::IDENTITY),
            1.0
        );
        assert_eq!(
            rounded_coverage(Point::new(0.5, 20.0), size, radii, Affine::IDENTITY),
            1.0
        );
    }

    #[test]
    fn only_the_named_corner_is_rounded() {
        let size = Size::new(40.0, 40.0);
        assert_eq!(
            rounded_coverage(Point::new(0.5, 0.5), size, CORNERS, Affine::IDENTITY),
            0.0
        );
        assert_eq!(
            rounded_coverage(Point::new(39.5, 0.5), size, CORNERS, Affine::IDENTITY),
            1.0
        );
        assert_eq!(
            rounded_coverage(Point::new(39.5, 39.5), size, CORNERS, Affine::IDENTITY),
            1.0
        );
        assert_eq!(
            rounded_coverage(Point::new(0.5, 39.5), size, CORNERS, Affine::IDENTITY),
            1.0
        );
    }

    /// A corner may reach past the middle of its sides when its
    /// neighbours are square. Picking the radius by quadrant cut the arc
    /// off at the midpoint and left the pixels beyond it opaque.
    #[test]
    fn a_corner_is_cut_across_its_full_extent() {
        let size = Size::new(40.0, 40.0);
        let radii = [40.0, 0.0, 0.0, 0.0];

        // Right of the midpoint, still under the top-left arc.
        assert_eq!(
            rounded_coverage(Point::new(21.5, 0.5), size, radii, Affine::IDENTITY),
            0.0
        );
        assert_eq!(
            rounded_coverage(Point::new(0.5, 21.5), size, radii, Affine::IDENTITY),
            0.0
        );
        // The arc meets the square corners' sides at a tangent, so their
        // pixels are all but covered, and the far side is untouched.
        assert!(rounded_coverage(Point::new(39.5, 0.5), size, radii, Affine::IDENTITY) > 0.99);
        assert!(rounded_coverage(Point::new(0.5, 39.5), size, radii, Affine::IDENTITY) > 0.99);
        assert_eq!(
            rounded_coverage(Point::new(30.0, 30.0), size, radii, Affine::IDENTITY),
            1.0
        );
    }

    #[test]
    fn the_edge_is_a_ramp_rather_than_a_step() {
        // On the arc itself coverage is about a half; a hard test would give
        // exactly 0 or 1 and the corner would stair-step.
        let size = Size::new(40.0, 40.0);
        let radii = [10.0; 4];
        let on_the_arc = Point::new(
            10.0 - 10.0 / std::f32::consts::SQRT_2,
            10.0 - 10.0 / std::f32::consts::SQRT_2,
        );
        let coverage = rounded_coverage(on_the_arc, size, radii, Affine::IDENTITY);
        assert!(
            (coverage - 0.5).abs() < 0.2,
            "expected a partial coverage on the arc, got {coverage}"
        );
    }

    #[test]
    fn a_radius_larger_than_the_rectangle_is_clamped_to_a_capsule() {
        // Two radii on one side cannot exceed that side, or opposite arcs
        // would overlap and the coverage would fold inside out.
        let size = Size::new(40.0, 20.0);
        let radii = [100.0; 4];
        assert_eq!(
            rounded_coverage(Point::new(20.0, 10.0), size, radii, Affine::IDENTITY),
            1.0
        );
        assert_eq!(
            rounded_coverage(Point::new(0.5, 0.5), size, radii, Affine::IDENTITY),
            0.0
        );
    }

    /// An infinite radius is the limit of a huge one, as CSS
    /// draws it — the largest that fits — where it was NaN, and the
    /// corner square.
    #[test]
    fn an_infinite_radius_is_the_largest_that_fits() {
        let size = Size::new(100.0, 40.0);
        let inf = f32::INFINITY;
        assert_eq!(clamp_radii(size, [inf; 4]), [20.0; 4]);
        assert_eq!(
            clamp_radii(size, [inf, 10.0, 5.0, 7.0]),
            [40.0, 0.0, 0.0, 0.0]
        );
        // Two on the 100 px side, one on each 40 px side.
        assert_eq!(
            clamp_radii(size, [inf, inf, 0.0, 0.0]),
            [40.0, 40.0, 0.0, 0.0]
        );
        assert_eq!(
            clamp_radii(size, [f32::NAN, -inf, inf, 3.0]),
            [0.0, 0.0, 40.0, 0.0]
        );
        // The same as a huge finite radius, to `f32`.
        let huge = clamp_radii(size, [1e30, 10.0, 5.0, 7.0]);
        assert_eq!(huge[0], 40.0);
        assert!(huge[1..].iter().all(|&v| v < 1e-20), "{huge:?}");
        // The capsule's corner pixel is cut, its middle kept.
        assert_eq!(
            rounded_coverage(Point::new(0.5, 0.5), size, [inf; 4], Affine::IDENTITY),
            0.0
        );
        assert_eq!(
            rounded_coverage(Point::new(50.0, 20.0), size, [inf; 4], Affine::IDENTITY),
            1.0
        );
    }

    fn rect(x: f32, y: f32, width: f32, height: f32) -> Rectangle {
        Rectangle {
            x,
            y,
            width,
            height,
        }
    }

    #[test]
    fn snap_to_grid_rounds_in_device_pixels() {
        assert_eq!(snap_to_grid(10.3, 2.0), 10.5);
        assert_eq!(snap_to_grid(20.7, 2.0), 20.5);
        assert_eq!(snap_to_grid(3.49, 1.0), 3.0);
        assert_eq!(snap_to_grid(-0.6, 1.0), -1.0);
    }

    #[test]
    fn lerp_hits_both_ends_and_the_middle() {
        assert_eq!(lerp(100.0, 200.0, 0.0), 100.0);
        assert_eq!(lerp(100.0, 200.0, 0.5), 150.0);
        assert_eq!(lerp(100.0, 200.0, 1.0), 200.0);
    }

    #[test]
    fn geometry_pads_by_bleed_and_scales_to_physical() {
        let geometry = composite_geometry(2, rect(5.0, 7.0, 10.0, 20.0), 2.0, 1.0, None);
        assert_eq!(geometry.physical, Size::new(28, 48));
        assert_eq!(geometry.texture_scale, 2.0);
        assert_eq!(geometry.cache_bounds, rect(3.0, 5.0, 14.0, 24.0));
    }

    #[test]
    fn geometry_applies_supersample_to_texture_only() {
        let geometry = composite_geometry(2, rect(0.0, 0.0, 10.0, 10.0), 1.0, 2.0, None);
        assert_eq!(geometry.physical, Size::new(28, 28));
        assert_eq!(geometry.texture_scale, 2.0);
        assert_eq!(geometry.cache_bounds.width, 14.0);
    }

    #[test]
    fn geometry_never_produces_zero_texture() {
        let geometry = composite_geometry(0, rect(0.0, 0.0, 0.0, 0.0), 1.0, 1.0, None);
        assert_eq!(geometry.physical, Size::new(1, 1));
    }

    #[test]
    fn an_unusable_scale_falls_back_to_one() {
        for scale in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            let geometry = composite_geometry(
                0,
                rect(0.0, 0.0, 10.0, 10.0),
                scale,
                1.0,
                Some(Point::ORIGIN),
            );
            assert_eq!(geometry.texture_scale, 1.0, "scale {scale}");
            assert_eq!(geometry.physical, Size::new(10, 10), "scale {scale}");
        }
    }

    #[test]
    fn degenerate_bounds_still_yield_a_texture() {
        for bounds in [
            rect(-5.0, -5.0, -10.0, -10.0),
            rect(f32::NAN, 0.0, f32::NAN, 4.0),
        ] {
            let geometry = composite_geometry(2, bounds, 1.0, 1.0, None);
            assert!(
                geometry.physical.width >= 1 && geometry.physical.height >= 1,
                "{bounds:?}"
            );
        }
    }

    #[test]
    fn layout_only_snaps_only_the_bounds_origin() {
        let bounds = rect(10.3, 20.7, 10.0, 10.0);
        let snapped = composite_geometry(0, bounds, 2.0, 1.0, Some(bounds.position()));
        // 10.3 * 2 = 20.6 -> 21 -> 10.5 ; 20.7 * 2 = 41.4 -> 41 -> 20.5
        assert_eq!(
            (snapped.cache_bounds.x, snapped.cache_bounds.y),
            (10.5, 20.5)
        );
        let plain = composite_geometry(0, bounds, 2.0, 1.0, None);
        assert_eq!((plain.cache_bounds.x, plain.cache_bounds.y), (10.3, 20.7));
    }

    #[test]
    fn an_anchored_origin_snaps_the_anchor_and_carries_the_travel() {
        // The card-header case: an ancestor re-centres this widget a fifth of
        // a device pixel per frame. Rounding the live origin turns that into a
        // staircase of whole-pixel jumps; anchoring it to the last resting
        // position keeps the travel intact and still lands on the grid the
        // moment the travel is zero.
        let anchor = Point::new(10.3, 20.7);
        let at_rest = composite_geometry(0, rect(10.3, 20.7, 10.0, 10.0), 2.0, 1.0, Some(anchor));
        // 10.3 * 2 = 20.6 -> 21 -> 10.5 ; 20.7 * 2 = 41.4 -> 41 -> 20.5
        assert_eq!(
            (at_rest.cache_bounds.x, at_rest.cache_bounds.y),
            (10.5, 20.5),
            "a resting widget is snapped outright"
        );

        let creep = 0.1;
        let travelled = composite_geometry(
            0,
            rect(10.3 + creep, 20.7 + creep, 10.0, 10.0),
            2.0,
            1.0,
            Some(anchor),
        );
        assert!((travelled.cache_bounds.x - (10.5 + creep)).abs() < 1e-5);
        assert!((travelled.cache_bounds.y - (20.5 + creep)).abs() < 1e-5);
        // The point of the whole exercise: sub-pixel travel survives.
        assert!(
            (travelled.cache_bounds.x - at_rest.cache_bounds.x - creep).abs() < 1e-5,
            "the travel was rounded away"
        );
    }

    fn close(a: Point, b: Point) -> bool {
        (a.x - b.x).abs() < 1e-4 && (a.y - b.y).abs() < 1e-4
    }

    fn plain(offset: Vector, factor: f32, bounds: Rectangle) -> Affine {
        effective_transform(
            offset,
            factor,
            &TransformList::new(),
            &TransformOrigin::CENTER,
            bounds,
        )
        .to_affine()
        .expect("2D")
    }

    #[test]
    fn scaling_about_a_centre_leaves_that_centre_fixed() {
        let bounds = rect(10.0, 20.0, 40.0, 20.0);
        let centre = Point::new(30.0, 30.0);
        let transform = plain(Vector::ZERO, 2.0, bounds);
        assert!(close(transform.map_point(centre), centre));
        let corner = transform.map_point(Point::new(bounds.x, bounds.y));
        assert!(close(corner, Point::new(-10.0, 10.0)));
    }

    #[test]
    fn without_a_list_the_map_is_the_old_translate_and_centred_scale() {
        // What `Cached` composited before transform lists existed, as iced
        // builds it, compared on a grid.
        let bounds = rect(7.0, -3.0, 31.0, 17.0);
        for (offset, factor) in [
            (Vector::ZERO, 1.0),
            (Vector::new(3.5, -2.25), 1.0),
            (Vector::new(-1.0, 4.0), 1.75),
            (Vector::ZERO, 0.5),
        ] {
            let c = bounds.center();
            let old = Transformation::translate(offset.x, offset.y)
                * Transformation::translate(c.x, c.y)
                * Transformation::scale(factor)
                * Transformation::translate(-c.x, -c.y);
            let new = plain(offset, factor, bounds);
            for y in 0..4 {
                for x in 0..4 {
                    let p = Point::new(x as f32 * 11.0, y as f32 * 6.0);
                    assert!(close(new.map_point(p), p * old), "{offset:?} {factor}");
                }
            }
        }
    }

    #[test]
    fn the_list_turns_about_the_origin_after_the_translation() {
        // A 20x10 bar turned a quarter about its top-left corner, then
        // moved: the corner stays put relative to the translation.
        let bounds = rect(100.0, 100.0, 20.0, 10.0);
        let map = effective_transform(
            Vector::new(5.0, 0.0),
            1.0,
            &TransformList::new().rotate(iced_core::Degrees(90.0)),
            &TransformOrigin::TOP_LEFT,
            bounds,
        )
        .to_affine()
        .expect("2D");
        assert!(close(
            map.map_point(Point::new(100.0, 100.0)),
            Point::new(105.0, 100.0)
        ));
        assert!(close(
            map.map_point(Point::new(120.0, 100.0)),
            Point::new(105.0, 120.0)
        ));
    }

    #[test]
    fn percentages_follow_the_bounds() {
        let list = TransformList::new()
            .translate(iced_animate::transform::Offset::with_fraction(-0.5), 0.0);
        for width in [40.0, 400.0] {
            let bounds = rect(0.0, 0.0, width, 10.0);
            let map =
                effective_transform(Vector::ZERO, 1.0, &list, &TransformOrigin::CENTER, bounds)
                    .to_affine()
                    .expect("2D");
            assert_eq!(map.translation(), Vector::new(-width / 2.0, 0.0));
        }
    }

    /// A 3D list turns about the origin too, and draws through the
    /// perspective it holds.
    #[test]
    fn a_3d_list_turns_about_the_origin() {
        let bounds = rect(0.0, 0.0, 100.0, 40.0);
        let list = TransformList::new()
            .perspective(200.0)
            .rotate_y(iced_core::Degrees(30.0));
        let map = effective_transform(Vector::ZERO, 1.0, &list, &TransformOrigin::CENTER, bounds);
        assert_eq!(map.to_affine(), None);
        // The origin stays put; the near (left, for a positive turn) edge
        // grows and the far one shrinks.
        let centre = map.map_point(bounds.center()).expect("in front");
        assert!(close(centre, bounds.center()));
        let left = map.map_point(Point::new(0.0, 0.0)).expect("in front");
        let right = map.map_point(Point::new(100.0, 0.0)).expect("in front");
        assert!(left.y < right.y, "{left:?} {right:?}");

        // An origin in depth turns the card about a point in front of it.
        let deep = TransformOrigin::CENTER.z(50.0);
        let turned = TransformList::new().rotate_y(iced_core::Degrees(90.0));
        let map = effective_transform(Vector::ZERO, 1.0, &turned, &deep, bounds).to_matrix();
        let [x, _, z, w] = map.map_point([50.0, 20.0, 0.0]);
        assert!(
            (x / w - 0.0).abs() < 1e-3 && (z / w - 50.0).abs() < 1e-3,
            "{x} {z}"
        );
    }

    #[test]
    fn a_distant_eye_draws_affine_and_a_near_one_does_not() {
        let extent = rect(0.0, 0.0, 100.0, 100.0);
        let turn = Matrix3d::with_rotation_y(iced_core::Degrees(2.0)).around([50.0, 50.0, 0.0]);
        let far = (Matrix3d::with_perspective(Some(1e7)) * turn).flatten();
        assert!(nearly_affine(far, extent, 1.0).is_some());
        let near = (Matrix3d::with_perspective(Some(200.0)) * turn).flatten();
        assert!(nearly_affine(near, extent, 1.0).is_none());
        // Exactly affine is itself.
        let affine = Affine::with_rotation(iced_core::Degrees(10.0));
        assert_eq!(nearly_affine(affine.into(), extent, 1.0), Some(affine));
    }

    #[test]
    fn a_cursor_over_a_point_behind_the_eye_points_at_nothing() {
        let map = (Matrix3d::with_perspective(Some(50.0))
            * Matrix3d::with_rotation_y(iced_core::Degrees(-45.0)))
        .flatten();
        // In front of the eye, the cursor finds its point again.
        let drawn = map.map_point(Point::new(-20.0, 5.0)).expect("in front");
        let mouse::Cursor::Available(found) =
            map_cursor_through(mouse::Cursor::Available(drawn), map)
        else {
            panic!("the point is in front of the eye");
        };
        assert!((found.x + 20.0).abs() < 1e-2 && (found.y - 5.0).abs() < 1e-2);
        // A point of the screen whose preimage is behind the eye.
        let behind = Homography::new([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, -0.02, 0.0, 1.0]);
        assert_eq!(
            map_cursor_through(mouse::Cursor::Available(Point::new(-100.0, 0.0)), behind),
            mouse::Cursor::Unavailable
        );
        assert_eq!(
            projective_clip(
                (Matrix3d::with_perspective(Some(50.0))
                    * Matrix3d::with_translation(0.0, 0.0, 100.0))
                .flatten(),
                rect(0.0, 0.0, 10.0, 10.0),
                &rect(-100.0, -100.0, 200.0, 200.0)
            ),
            None
        );
    }

    /// A scale a hair off one is kept, and whether it counts as a
    /// translation is measured in device pixels over the content it moves.
    #[test]
    fn a_scale_near_one_is_negligible_only_over_small_content() {
        let small = rect(0.0, 0.0, 10.0, 10.0);
        let transform = plain(Vector::ZERO, 1.0 + 5e-5, small);
        assert!(!transform.is_translation());
        assert!(nearly_translation(transform, small, 2.0));
        assert!(nearly_axis_aligned(transform, small, 2.0));
        assert!(expressible(transform, small, 2.0).is_some());

        // The same scale moves the far edge of a 16 000 px layer by 0.4 px.
        let tall = rect(0.0, 0.0, 10.0, 16_000.0);
        let transform = plain(Vector::ZERO, 1.0 + 5e-5, tall);
        assert!(!nearly_translation(transform, tall, 1.0));
        assert!(nearly_axis_aligned(transform, tall, 1.0));
        assert!(
            expressible(transform, tall, 1.0).is_some(),
            "a uniform scale"
        );

        // And a skew of 0.000 09 is neither axis-aligned nor expressible
        // there, yet is over a small box.
        let skew = Affine::new(1.0, 0.0, 0.000_09, 1.0, 0.0, 0.0);
        assert!(!nearly_axis_aligned(skew, tall, 1.0));
        assert!(expressible(skew, tall, 1.0).is_none());
        assert!(nearly_axis_aligned(skew, small, 1.0));
    }

    #[test]
    fn cursor_maps_through_the_inverse_transform() {
        let transform = Affine::with_translation(Vector::new(10.0, 5.0))
            * Affine::with_rotation(iced_core::Degrees(30.0))
            * Affine::with_scale(2.0, -1.0);
        let world = Point::new(30.0, 25.0);
        let mouse::Cursor::Available(p) = map_cursor(mouse::Cursor::Available(world), transform)
        else {
            panic!("cursor kind changed")
        };
        assert!(close(transform.map_point(p), world));
    }

    #[test]
    fn a_levitating_cursor_is_mapped_like_an_available_one() {
        let transform = Affine::with_translation(Vector::new(10.0, 5.0));
        let mouse::Cursor::Levitating(p) =
            map_cursor(mouse::Cursor::Levitating(Point::new(30.0, 25.0)), transform)
        else {
            panic!("cursor kind changed")
        };
        assert_eq!(p, Point::new(20.0, 20.0));
    }

    #[test]
    fn a_singular_transform_makes_the_cursor_unavailable() {
        for transform in [
            Affine::with_scale(0.0, 0.0),
            Affine::with_scale(1.0, 0.0),
            Affine::new(1.0, 1.0, 1.0, 1.0, 0.0, 0.0),
        ] {
            assert!(
                matches!(
                    map_cursor(mouse::Cursor::Available(Point::new(3.0, 4.0)), transform),
                    mouse::Cursor::Unavailable
                ),
                "{transform:?}"
            );
        }
    }

    /// However small, a scale that can be undone maps the cursor (to within
    /// one unit: `f32` rounding of the inverse at `4e5`).
    #[test]
    fn a_tiny_scale_still_maps_the_cursor() {
        for scale in [1e-5_f32, -1e-5] {
            let mapped = map_cursor(
                mouse::Cursor::Available(Point::new(3.0, 4.0)),
                Affine::with_scale(scale, scale),
            );
            let mouse::Cursor::Available(p) = mapped else {
                panic!("scale {scale}: {mapped:?}");
            };
            assert!(
                (p.x - 3.0 / scale).abs() <= 1.0 && (p.y - 4.0 / scale).abs() <= 1.0,
                "scale {scale}: {p:?}"
            );
        }
    }

    #[test]
    fn snapping_lands_the_texture_origin_on_a_device_pixel() {
        let origin = Point::new(8.3, 18.7);
        let scale = 2.0;
        let user = Affine::with_translation(Vector::new(0.37, -0.21));
        let snapped = snap_transform(user, origin, scale);
        let moved = snapped.map_point(origin);
        let device = (moved.x * scale, moved.y * scale);
        assert!(
            (device.0 - device.0.round()).abs() < 1e-3,
            "x on the grid: {device:?}"
        );
        assert!(
            (device.1 - device.1.round()).abs() < 1e-3,
            "y on the grid: {device:?}"
        );
        // …and the snap moved it by at most half a device pixel.
        let unsnapped = user.map_point(origin);
        assert!(((unsnapped.x - moved.x) * scale).abs() <= 0.5 + 1e-3);
        assert!(((unsnapped.y - moved.y) * scale).abs() <= 0.5 + 1e-3);
    }

    #[test]
    fn snapping_keeps_the_scale_and_lands_on_the_grid_when_scaled() {
        let origin = Point::new(1.3, 2.4);
        let user = Affine::with_translation(Vector::new(1.1, 2.2)) * Affine::with_scale(2.0, 2.0);
        let snapped = snap_transform(user, origin, 2.0);
        let [a, _, _, d, _, _] = snapped.to_array();
        assert!((a - 2.0).abs() < 1e-6 && (d - 2.0).abs() < 1e-6);
        let moved = snapped.map_point(origin);
        assert!(((moved.x * 2.0) - (moved.x * 2.0).round()).abs() < 1e-3);
        assert!(((moved.y * 2.0) - (moved.y * 2.0).round()).abs() < 1e-3);
    }

    #[test]
    fn the_closest_transformation_keeps_the_centre_and_the_area() {
        let bounds = rect(0.0, 0.0, 20.0, 10.0);
        let turned = Affine::with_rotation(iced_core::Degrees(90.0))
            .around(bounds.center())
            .then(Affine::with_scale(2.0, 2.0));
        let closest = closest_transformation(turned, bounds).expect("finite");
        assert!(close(
            bounds.center() * closest,
            turned.map_point(bounds.center())
        ));
        assert!((closest.scale_factor() - 2.0).abs() < 1e-5);

        let exact = Affine::with_translation(Vector::new(3.0, 1.0));
        assert_eq!(
            closest_transformation(exact, bounds).map(Affine::from),
            Some(exact)
        );
    }

    /// The fallback's scale is the square root of an area that overflows
    /// `f32` long before the root does: it is computed wide, and a map with
    /// no finite fallback has none, rather than a non-finite one that
    /// passes every comparison by being NaN.
    #[test]
    fn the_closest_transformation_survives_an_overflowing_area() {
        let bounds = rect(20.0, 20.0, 40.0, 40.0);
        let huge = Affine::with_scale(1e20, 2e20).around(bounds.position());
        let closest = closest_transformation(huge, bounds).expect("a finite fallback");
        assert!(Affine::from(closest).is_finite());
        assert!((closest.scale_factor() / 1.414_213_6e20 - 1.0).abs() < 1e-5);
        // It is no stand-in for the map, and must not be taken for one.
        assert!(expressible(huge, bounds, 1.0).is_none());
        // Axis-aligned it is, though, at any size: its cross terms are
        // exactly zero. A cross term moves the far corner past a pixel.
        assert!(nearly_axis_aligned(huge, rect(0.0, 0.0, 4e18, 40.0), 1.0));
        let skewed = Affine::new(1e20, 0.0, 1.0, 2e20, 0.0, 0.0);
        assert!(!nearly_axis_aligned(
            skewed,
            rect(0.0, 0.0, 4e18, 40.0),
            1.0
        ));
        let overflowing = Affine::new(1e20, 1e20, 1e20, 2e20, 0.0, 0.0);
        assert!(!nearly_axis_aligned(
            overflowing,
            rect(0.0, 0.0, 3e38, 3e38),
            1.0
        ));

        // A map with no exact form whose centre lands past `f32::MAX` has
        // no fallback at all.
        let past = Affine::with_scale(3e38, 2e38);
        assert!(closest_transformation(past, rect(0.0, 0.0, 40.0, 40.0)).is_none());
        assert!(expressible(past, rect(0.0, 0.0, 40.0, 40.0), 1.0).is_none());
    }

    /// A plain scale and translation of content `1e31` wide is axis-aligned
    /// (and no translation): measured on the maps' difference, not on `f32`
    /// corners that far out, which lose every pixel to rounding (a far
    /// layer was then drawn off the grid under `Snap`, half a pixel from
    /// the same layer with near content). Snapping it stays finite.
    #[test]
    fn far_content_keeps_a_plain_scale_axis_aligned() {
        let far = rect(0.0, 0.0, 4.063_097_6e31, 4.063_097_6e31);
        let map = Affine::new(0.5, 0.0, 0.0, 0.5, 5.5, 10.0);
        assert!(nearly_axis_aligned(map, far, 1.0));
        assert!(!nearly_translation(map, far, 1.0));
        assert!(nearly_translation(
            Affine::with_translation(Vector::new(5.5, 10.0)),
            far,
            1.0
        ));
        let skew = Affine::new(0.5, 0.0, 1e-30, 0.5, 5.5, 10.0);
        assert!(!nearly_axis_aligned(skew, far, 1.0));
        let snapped = snap_transform(map, Point::new(-2.0, -2.0), 1.0);
        assert_eq!(snapped.to_array(), [0.5, 0.0, 0.0, 0.5, 6.0, 10.0]);
        // An origin whose image leaves `f32` is not snapped (no NaN).
        let huge = Affine::with_scale(3e38, 3e38);
        assert_eq!(snap_transform(huge, Point::new(2.0, 2.0), 1.0), huge);
    }

    #[test]
    fn snap_policy_truth_table() {
        let filter = FilterQuality::CatmullRom;

        for has_live_scale in [false, true] {
            for translation_only in [false, true] {
                for at_rest in [false, true] {
                    assert!(snap_decision(
                        filter,
                        PixelSnap::Always,
                        has_live_scale,
                        translation_only,
                        at_rest
                    ));
                    assert!(!snap_decision(
                        filter,
                        PixelSnap::Never,
                        has_live_scale,
                        translation_only,
                        at_rest
                    ));
                    assert!(!snap_decision(
                        filter,
                        PixelSnap::LayoutOnly,
                        has_live_scale,
                        translation_only,
                        at_rest
                    ));
                    assert_eq!(
                        snap_decision(
                            filter,
                            PixelSnap::Auto,
                            has_live_scale,
                            translation_only,
                            at_rest
                        ),
                        !has_live_scale && translation_only && at_rest
                    );
                }
            }
        }
    }

    #[test]
    fn the_snap_tier_overrides_every_pixel_snap_policy() {
        for mode in [
            PixelSnap::Auto,
            PixelSnap::Always,
            PixelSnap::Never,
            PixelSnap::LayoutOnly,
        ] {
            for has_live_scale in [false, true] {
                for translation_only in [false, true] {
                    for at_rest in [false, true] {
                        assert!(snap_decision(
                            FilterQuality::Snap,
                            mode,
                            has_live_scale,
                            translation_only,
                            at_rest
                        ));
                    }
                }
            }
        }
    }

    #[test]
    fn the_filtering_tiers_leave_the_snap_policy_alone() {
        // `Bilinear` reconstructs in the shader, so it must not smuggle in a
        // snap the way `Snap` does.
        assert!(!snap_decision(
            FilterQuality::Bilinear,
            PixelSnap::Never,
            false,
            true,
            true
        ));
        assert!(snap_decision(
            FilterQuality::Bilinear,
            PixelSnap::Auto,
            false,
            true,
            true
        ));
    }

    /// A pager at a fractional origin, its page slid horizontally and centred
    /// vertically by fractional amounts inside it. Every component is off the
    /// device grid at scale 2 — including both `y` values — so a policy that
    /// snaps one axis, or one part of an axis, and not another is visible in
    /// the result.
    fn pager_and_page() -> (Rectangle, Rectangle) {
        let pager = Rectangle::new(Point::new(10.3, 4.1), Size::new(100.0, 50.0));
        let page = Rectangle::new(Point::new(10.3 - 21.7, 4.1 + 0.37), Size::new(100.0, 50.0));
        (pager, page)
    }

    #[test]
    fn the_fixture_sits_off_the_device_grid_on_both_axes() {
        // Guards every assertion below: on-grid values would make "snapped"
        // and "left alone" indistinguishable.
        let (pager, page) = pager_and_page();

        for value in [pager.x, pager.y, page.x, page.y] {
            assert_ne!(
                snap_to_grid(value, 2.0),
                value,
                "{value} is already on the grid"
            );
        }
    }

    #[test]
    fn always_snaps_the_whole_page_origin() {
        let (pager, page) = pager_and_page();
        let snapped = pager_page_bounds(
            FilterQuality::CatmullRom,
            PixelSnap::Always,
            page,
            pager,
            2.0,
        );

        assert_eq!(snapped.x, snap_to_grid(page.x, 2.0));
        assert_eq!(snapped.y, snap_to_grid(page.y, 2.0));
        assert_eq!(snapped.size(), page.size());
    }

    #[test]
    fn the_snap_tier_snaps_a_page_whatever_the_policy_says() {
        let (pager, page) = pager_and_page();

        for mode in [
            PixelSnap::Auto,
            PixelSnap::Always,
            PixelSnap::Never,
            PixelSnap::LayoutOnly,
        ] {
            let snapped = pager_page_bounds(FilterQuality::Snap, mode, page, pager, 2.0);
            assert_eq!(snapped.x, snap_to_grid(page.x, 2.0), "{mode:?}");
            assert_eq!(snapped.y, snap_to_grid(page.y, 2.0), "{mode:?}");
        }
    }

    #[test]
    fn layout_only_keeps_the_slide_fractional_but_still_snaps_the_vertical() {
        let (pager, page) = pager_and_page();
        let snapped = pager_page_bounds(
            FilterQuality::CatmullRom,
            PixelSnap::LayoutOnly,
            page,
            pager,
            2.0,
        );

        // Horizontally the page's offset inside the pager survives untouched,
        // so the slide still glides...
        assert!((snapped.x - snap_to_grid(pager.x, 2.0) - (page.x - pager.x)).abs() < 1e-6);
        // ...and the page's own origin stays off the grid, unlike `Always`.
        assert_ne!(snapped.x, snap_to_grid(page.x, 2.0));

        // Vertically it is snapped outright: that axis carries no motion of
        // its own, and integer phase there is what keeps text crisp.
        assert_eq!(snapped.y, snap_to_grid(page.y, 2.0));

        // Moving the pager by a sub-pixel amount must not change the
        // horizontal phase: that is what this tier is for.
        let nudged = pager_page_bounds(
            FilterQuality::CatmullRom,
            PixelSnap::LayoutOnly,
            Rectangle {
                x: page.x + 0.2,
                ..page
            },
            Rectangle {
                x: pager.x + 0.2,
                ..pager
            },
            2.0,
        );
        assert!(
            (nudged.x - snapped.x).abs() < 1e-6,
            "a sub-pixel layout shift changed the resampling phase"
        );
    }

    #[test]
    fn auto_snaps_only_the_axis_the_slide_does_not_move() {
        let (pager, page) = pager_and_page();
        let placed =
            pager_page_bounds(FilterQuality::CatmullRom, PixelSnap::Auto, page, pager, 2.0);

        // The slide is horizontal, so x must stay exactly where the layout
        // put it or the page steps by whole device pixels.
        assert_eq!(placed.x, page.x);
        // y moves only because the pager interpolates its height, so snapping
        // it keeps the text crisp and collapses the shader kernel to three taps.
        assert_eq!(placed.y, snap_to_grid(page.y, 2.0));
        assert_ne!(placed.y, page.y, "the fixture's y must be off the grid");
    }

    #[test]
    fn never_leaves_both_axes_alone() {
        let (pager, page) = pager_and_page();

        assert_eq!(
            pager_page_bounds(
                FilterQuality::CatmullRom,
                PixelSnap::Never,
                page,
                pager,
                2.0
            ),
            page
        );
    }

    #[test]
    fn every_snapping_policy_puts_the_vertical_axis_on_the_device_grid() {
        // The property the sharpness of a slide depends on: one axis at
        // integer phase. Only the explicit opt-out gives it up.
        let (pager, page) = pager_and_page();

        for mode in [PixelSnap::Auto, PixelSnap::Always, PixelSnap::LayoutOnly] {
            let placed = pager_page_bounds(FilterQuality::CatmullRom, mode, page, pager, 2.0);
            let device_y = placed.y * 2.0;
            assert!(
                (device_y - device_y.round()).abs() < 1e-4,
                "{mode:?} left y at a fractional device phase: {device_y}"
            );
        }
    }

    #[test]
    fn a_placed_page_shows_its_content_exactly_where_the_policy_says() {
        // Ties the three rules `Pager::draw` composes together: the policy
        // places the origin, `composite_geometry` insets it by `BLEED` made
        // whole texels (`inset`), and the record puts the content
        // `inset` back in. The snap must displace
        // the *image*; if it leaked into the recorded content instead, the
        // texture (recorded once, reused all slide) would carry a stale
        // sub-pixel phase.
        const BLEED: u32 = 2;
        let (pager, page) = pager_and_page();
        let scale = 2.0;

        for (mode, expected) in [
            (PixelSnap::Always, snap_to_grid(page.x, scale)),
            (PixelSnap::Never, page.x),
            (
                PixelSnap::LayoutOnly,
                snap_to_grid(pager.x, scale) + (page.x - pager.x),
            ),
        ] {
            let placed = pager_page_bounds(FilterQuality::CatmullRom, mode, page, pager, scale);
            let composite = composite_geometry(BLEED, placed, scale, 1.0, None);
            let on_screen = composite.cache_bounds.x + composite.inset_x;

            assert!(
                (on_screen - expected).abs() < 1e-6,
                "{mode:?}: content at {on_screen}, expected {expected}"
            );
        }
    }

    #[test]
    fn supersample_in_motion_only_raises_the_factor_in_motion() {
        assert_eq!(record_supersample(1.0, false, false), 1.0);
        assert_eq!(record_supersample(1.0, true, true), 1.0);
        assert_eq!(record_supersample(1.0, true, false), 1.5);
        assert_eq!(record_supersample(2.0, true, false), 2.0);
    }

    #[test]
    fn the_content_sits_bleed_inside_the_padded_texture() {
        let geometry = composite_geometry(2, rect(10.0, 20.0, 30.5, 40.0), 1.0, 1.0, None);
        assert_eq!(geometry.content_bounds, rect(10.0, 20.0, 30.5, 40.0));
        assert_eq!(
            (geometry.cache_bounds.x, geometry.cache_bounds.y),
            (8.0, 18.0)
        );
        // The texture rounds up to whole pixels; the content does not grow
        // with it.
        assert!(geometry.cache_bounds.width >= 34.5);
    }

    /// At rest (`LayoutOnly`, no supersample) the texture's first
    /// texel and the content's origin inside it are whole device pixels at
    /// every scale, fractional ones included (1.25: a 2-logical-pixel bleed
    /// is 2.5 device pixels, made 3), with at least `bleed` logical pixels
    /// of padding and at most one texel more. In `f64` from the `f32`
    /// geometry, to within `f32`'s rounding of the logical values.
    #[test]
    fn a_resting_texture_lies_on_the_device_grid_at_every_scale() {
        let mut off = Vec::new();
        for scale in [0.75_f32, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 3.0] {
            for anchor in [Point::new(12.37, 14.61), Point::new(3.5, 7.25)] {
                let bounds = Rectangle::new(anchor, Size::new(240.0, 40.0));
                let g = composite_geometry(2, bounds, scale, 1.0, Some(anchor));
                let device = f64::from(g.cache_bounds.x) * f64::from(scale);
                let inset = f64::from(g.inset_x) * f64::from(scale);
                let whole = |v: f64| (v - v.round()).abs() < 1e-3;
                if !whole(device) || !whole(inset) {
                    off.push((scale, device, inset));
                }
                assert!(
                    g.inset_x >= 2.0 && g.inset_x * scale < 2.0 * scale + 1.0,
                    "{scale}"
                );
                assert!(
                    (g.content_bounds.x - g.cache_bounds.x - g.inset_x).abs() < 1e-4,
                    "{scale}"
                );
            }
        }
        assert!(off.is_empty(), "off the device grid: {off:?}");
    }

    #[test]
    fn the_composite_is_clipped_to_the_viewport() {
        let cache_bounds = rect(0.0, 0.0, 100.0, 100.0);
        let viewport = rect(0.0, 0.0, 200.0, 50.0);
        let clip = composite_clip(
            cache_bounds,
            Affine::with_translation(Vector::new(30.0, 0.0)),
            &viewport,
        )
        .expect("overlaps");
        assert_eq!(clip, rect(30.0, 0.0, 100.0, 50.0));
        assert!(
            composite_clip(
                cache_bounds,
                Affine::with_translation(Vector::new(0.0, 60.0)),
                &viewport
            )
            .is_none()
        );
    }

    #[test]
    fn a_rotated_composite_is_clipped_to_its_bounds_and_their_ramp() {
        let cache_bounds = rect(0.0, 0.0, 20.0, 20.0);
        let viewport = rect(-100.0, -100.0, 400.0, 400.0);
        let turned = Affine::with_rotation(iced_core::Degrees(45.0)).around(Point::new(10.0, 10.0));
        let clip = composite_clip(cache_bounds, turned, &viewport).expect("visible");
        let half = 10.0 * std::f32::consts::SQRT_2;
        assert!((clip.x - (10.0 - half - 1.0)).abs() < 1e-3);
        assert!((clip.width - (2.0 * half + 2.0)).abs() < 1e-3);
    }

    /// Circular corners through the elliptical functions are the circular
    /// functions bit for bit (exact: the same code runs).
    #[test]
    fn circular_corners_take_the_circular_path_exactly() {
        let size = Size::new(40.0, 30.0);
        let skew = Affine::new(1.0, 0.3, -0.2, 0.9, 0.0, 0.0);
        for radii in [
            [0.0; 4],
            [10.0, 4.0, 0.0, 25.0],
            [f32::INFINITY; 4],
            [1e30; 4],
        ] {
            let pairs = radii.map(|r| [r, r]);
            assert_eq!(
                clamp_corners(size, pairs),
                clamp_radii(size, radii).map(|r| [r, r])
            );
            for i in 0..41 {
                for j in 0..31 {
                    let p = Point::new(i as f32 - 0.25, j as f32 + 0.5);
                    assert_eq!(
                        rounded_coverage_corners(p, size, pairs, skew).to_bits(),
                        rounded_coverage(p, size, radii, skew).to_bits()
                    );
                    let bounds = Rectangle::new(Point::new(2.0, 3.0), size);
                    assert_eq!(
                        point_in_corners(p, bounds, pairs),
                        point_in_rounded_rect(p, bounds, radii)
                    );
                }
            }
        }
    }

    /// An ellipse 20 wide and 10 tall at the top-left: cut along the
    /// ellipse, not a circle of either radius.
    #[test]
    fn an_elliptical_corner_is_cut_along_its_ellipse() {
        let size = Size::new(40.0, 40.0);
        let radii = [[20.0, 10.0], [0.0; 2], [0.0; 2], [0.0; 2]];
        let at = |x: f32, y: f32| {
            rounded_coverage_corners(Point::new(x, y), size, radii, Affine::IDENTITY)
        };
        // Outside the ellipse near the corner, inside past it; exact at the
        // clamped ends of the ramp.
        assert_eq!(at(1.0, 1.0), 0.0);
        assert_eq!(at(20.0, 20.0), 1.0);
        // On the ellipse at 45° in its own units: half covered (the ramp is
        // one device pixel wide, centred on the curve; 1e-3 for rounding).
        let (cx, cy) = (
            20.0 - 20.0 * std::f32::consts::FRAC_1_SQRT_2,
            10.0 - 10.0 * std::f32::consts::FRAC_1_SQRT_2,
        );
        assert!((at(cx, cy) - 0.5).abs() < 1e-3, "{}", at(cx, cy));
        // The ellipse keeps (3, 8) ((17/20)² + (2/10)² < 1, 2.4 px inside),
        // which a 20 px circle cuts (0.8 px outside, past the half-pixel ramp).
        assert!(at(3.0, 8.0) > 0.99);
        assert!(
            rounded_coverage(
                Point::new(3.0, 8.0),
                size,
                [20.0, 0.0, 0.0, 0.0],
                Affine::IDENTITY
            ) < 0.01
        );
        let bounds = Rectangle::with_size(size);
        assert!(point_in_corners(Point::new(3.0, 8.0), bounds, radii));
        assert!(!point_in_corners(Point::new(1.0, 1.0), bounds, radii));
    }

    /// CSS "Overlapping Curves" for ellipses: horizontal radii share the
    /// top and bottom, vertical ones the sides; one factor for all. A
    /// corner with one zero radius is square.
    #[test]
    fn elliptical_radii_are_scaled_together() {
        let size = Size::new(40.0, 100.0);
        let radii = [[30.0, 10.0], [30.0, 20.0], [0.0, 5.0], [4.0, 8.0]];
        // Top: 30 + 30 > 40, so f = 40/60; the sides fit.
        let f = 40.0_f64 / 60.0;
        let scaled = |r: f32| (f64::from(r) * f) as f32;
        assert_eq!(
            clamp_corners(size, radii),
            [
                [scaled(30.0), scaled(10.0)],
                [scaled(30.0), scaled(20.0)],
                [0.0, 0.0],
                [scaled(4.0), scaled(8.0)],
            ]
        );
        assert!(!rounds([[0.0, 5.0], [3.0, 0.0], [0.0; 2], [f32::NAN, 2.0]]));
        assert!(rounds(radii));
    }
}
