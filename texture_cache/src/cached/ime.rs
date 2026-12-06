//! Preserve a focused child's plane until its caret reaches the outer layer.
//! An iced shell carries only an axis-aligned rectangle. Taking its bounds
//! at every layer would enlarge a rotated caret and discard member depth.

use iced_animate::transform::{Affine, Matrix3d};
use iced_core::{InputMethod, Point, Rectangle, Shell, Size};

use crate::layer_context;
use crate::node::Picture;
use crate::renderer::Backend;
use crate::warp::{Genie, Warp};

/// A caret on its source plane and the rectangle last reported to iced.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Caret {
    source: Rectangle,
    matrix: Matrix3d,
    reported: Rectangle,
    hidden_backface: bool,
}

impl Caret {
    fn new(source: Rectangle) -> Self {
        Self {
            source,
            matrix: Matrix3d::IDENTITY,
            reported: source,
            hidden_backface: false,
        }
    }

    fn projected(self) -> Option<Rectangle> {
        if self.hidden_backface && !self.matrix.is_backface_visible() {
            return None;
        }
        let plane = self.matrix.flatten();
        plane.inverse()?;
        let m = self.matrix.to_array();
        let near = crate::sampling::near_w(&m, self.source)?.max(1.0e-6);
        let project = |lx: f32, ly: f32| -> [f64; 3] {
            let x = f64::from(lx);
            let y = f64::from(ly);
            [
                f64::from(m[0]) * x + f64::from(m[4]) * y + f64::from(m[12]),
                f64::from(m[1]) * x + f64::from(m[5]) * y + f64::from(m[13]),
                f64::from(m[3]) * x + f64::from(m[7]) * y + f64::from(m[15]),
            ]
        };
        let corners = [
            project(self.source.x, self.source.y),
            project(self.source.x + self.source.width, self.source.y),
            project(
                self.source.x + self.source.width,
                self.source.y + self.source.height,
            ),
            project(self.source.x, self.source.y + self.source.height),
        ];
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        let mut count = 0usize;
        let mut include = |v: [f64; 3]| {
            if v[2] > 0.0 && v[0].is_finite() && v[1].is_finite() && v[2].is_finite() {
                let px = v[0] / v[2];
                let py = v[1] / v[2];
                if px.is_finite() && py.is_finite() {
                    min_x = min_x.min(px);
                    min_y = min_y.min(py);
                    max_x = max_x.max(px);
                    max_y = max_y.max(py);
                    count += 1;
                }
            }
        };
        for i in 0..4 {
            let p = corners[i];
            let q = corners[(i + 1) % 4];
            let p_in = p[2] >= near;
            let q_in = q[2] >= near;
            if p_in {
                include(p);
            }
            if p_in != q_in {
                let denom = p[2] - q[2];
                if denom.abs() > 1.0e-18 {
                    let t = ((p[2] - near) / denom).clamp(0.0, 1.0);
                    include([p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t, near]);
                }
            }
        }
        if count == 0 {
            return None;
        }
        let rect = Rectangle::new(
            Point::new(min_x as f32, min_y as f32),
            Size::new((max_x - min_x) as f32, (max_y - min_y) as f32),
        );
        crate::geometry::is_finite(rect).then_some(rect)
    }

    fn placed(
        child: Option<Self>,
        cursor: Rectangle,
        picture: &Picture,
        backend: Backend,
    ) -> Option<Self> {
        if picture.hidden {
            return None;
        }
        let mut caret = child.unwrap_or_else(|| Self::new(cursor));
        let mut transform = picture.composite.transform.to_matrix();
        if child.is_some() {
            // A scrollable between the layers can translate its child's IME
            // request while forwarding it in the enclosing layer's shell.
            let shift = cursor.position() - caret.reported.position();
            let perspective = picture.perspective.unwrap_or(Matrix3d::IDENTITY);
            caret.matrix =
                perspective * Matrix3d::with_translation(shift.x, shift.y, 0.0) * caret.matrix;
            if !picture.preserves {
                caret.matrix = caret.matrix.flattened();
            }
        } else {
            let shift = picture.geometry.content_bounds.position() - picture.layout_origin;
            caret.source = cursor + shift;
        }

        if picture.crop.is_some() || picture.composite.warp.is_live() {
            let area = caret.projected()?;
            let area = picture
                .crop
                .map_or(Some(area), |crop| clip_caret(area, crop))?;
            caret = Self::new(area);
            let frame = picture.content;
            let warp = picture.composite.warp;
            if let Warp::Genie(genie) = warp
                && warp.is_live()
            {
                let fallback = warp.affine_transform(frame)?;
                if backend == Backend::Wgpu {
                    caret.source = warped_area(genie, frame, area)?;
                } else {
                    transform = transform * Matrix3d::from(Affine::from(fallback));
                }
            }
        }
        caret.matrix = transform * caret.matrix;
        // Backface visibility applies to this plane inside a 3D context.
        // A preserving ancestor's own back face doesn't hide member planes.
        if child.is_none() || picture.grouped {
            caret.hidden_backface = picture.backface
                == iced_animate::transform::scene::BackfaceVisibility::Hidden
                && (picture.preserves || layer_context::updating().1.is_some());
        }
        Some(caret)
    }
}

/// Clips a caret rectangle against `bounds` using closed-interval overlap on
/// zero-width or zero-height axes, so a vertical 0-width text caret straddling
/// the top or bottom edge of `bounds` is preserved rather than discarded.
fn clip_caret(area: Rectangle, bounds: Rectangle) -> Option<Rectangle> {
    if !crate::geometry::is_finite(area)
        || !crate::geometry::is_finite(bounds)
        || bounds.width <= 0.0
        || bounds.height <= 0.0
    {
        return None;
    }
    let x0 = area.x.max(bounds.x);
    let x1 = (area.x + area.width).min(bounds.x + bounds.width);
    let y0 = area.y.max(bounds.y);
    let y1 = (area.y + area.height).min(bounds.y + bounds.height);
    let x_ok = if area.width > 0.0 { x1 > x0 } else { x1 >= x0 };
    let y_ok = if area.height > 0.0 { y1 > y0 } else { y1 >= y0 };
    (x_ok && y_ok).then(|| {
        Rectangle::new(
            Point::new(x0, y0),
            Size::new((x1 - x0).max(0.0), (y1 - y0).max(0.0)),
        )
    })
}

/// The shader warps each source row to a horizontal interval, with its
/// edges and height monotone. Include the row just reaching the anchor
/// when only part of the input rectangle is still drawn.
fn warped_area(genie: Genie, frame: Rectangle, area: Rectangle) -> Option<Rectangle> {
    let area = clip_caret(area, frame)?;
    let (_, swallowed) = genie.phases();
    let (_, from_bottom) = genie.flips();
    let mut top = (area.y - frame.y) / frame.height;
    let mut bottom = (area.y + area.height - frame.y) / frame.height;
    if from_bottom {
        bottom = bottom.min(1.0 - swallowed);
    } else {
        top = top.max(swallowed);
    }
    if top > bottom {
        return None;
    }
    let mut warped: Option<Rectangle> = None;
    for x in [area.x, area.x + area.width] {
        for row in [top, bottom] {
            let (u, v) = genie.destination((x - frame.x) / frame.width, row)?;
            let p = Point::new(frame.x + u * frame.width, frame.y + v * frame.height);
            let point = Rectangle::new(p, Size::ZERO);
            warped = Some(warped.map_or(point, |rect| rect.union(&point)));
        }
    }
    warped
}

pub(super) fn forward<Message>(
    local: &mut Shell<'_, Message>,
    target: &Shell<'_, Message>,
    child: Option<Caret>,
    picture: &Picture,
    backend: Backend,
    viewport: Rectangle,
) {
    let InputMethod::Enabled { cursor, .. } = local.input_method_mut() else {
        return;
    };
    let Some(mut caret) = Caret::placed(child, *cursor, picture, backend) else {
        *local.input_method_mut() = InputMethod::Disabled;
        return;
    };
    let projected = caret.projected();
    caret.reported = projected.unwrap_or(*cursor);
    if layer_context::forward_caret(target, caret) {
        // A containing 3D transform may bring even an edge-on plane back into view.
        *cursor = caret.reported;
    } else if let Some(area) = projected.and_then(|area| clip_caret(area, viewport)) {
        *cursor = area;
    } else {
        *local.input_method_mut() = InputMethod::Disabled;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced_core::{Degrees, Point, Size};

    #[test]
    fn behind_the_eye_caret_is_rejected_and_straddling_eye_is_clipped_finitely() {
        // Push the caret entirely behind the camera (`perspective(50px) translateZ(100px)` -> w = -1).
        let behind =
            Matrix3d::with_perspective(Some(50.0)) * Matrix3d::with_translation(0.0, 0.0, 100.0);
        let caret = Caret {
            source: Rectangle::new(Point::new(10.0, 10.0), Size::new(0.0, 16.0)),
            matrix: behind,
            reported: Rectangle::default(),
            hidden_backface: false,
        };
        assert!(
            caret.projected().is_none(),
            "a caret wholly behind the eye must return None"
        );

        // Tilt a plane steeply around Y so part of the caret crosses behind the eye (`w <= 0`).
        let straddling = Matrix3d::with_perspective(Some(40.0))
            * Matrix3d::with_translation(0.0, 0.0, 35.0)
            * Matrix3d::with_rotation_y(Degrees(60.0));
        let partial = Caret {
            source: Rectangle::new(Point::new(-20.0, 10.0), Size::new(40.0, 16.0)),
            matrix: straddling,
            reported: Rectangle::default(),
            hidden_backface: false,
        };
        let projected = partial
            .projected()
            .expect("straddling caret must project its in-front portion");
        assert!(crate::geometry::is_finite(projected));
    }

    #[test]
    fn zero_width_vertical_caret_straddling_viewport_edge_is_preserved() {
        let viewport = Rectangle::new(Point::new(0.0, 0.0), Size::new(200.0, 100.0));
        // Straddling top edge (y = -4..12) with width = 0.0.
        let top = Rectangle::new(Point::new(42.0, -4.0), Size::new(0.0, 16.0));
        assert_eq!(
            clip_caret(top, viewport),
            Some(Rectangle::new(Point::new(42.0, 0.0), Size::new(0.0, 12.0)))
        );
        // Straddling bottom edge (y = 92..108) with width = 0.0.
        let bottom = Rectangle::new(Point::new(42.0, 92.0), Size::new(0.0, 16.0));
        assert_eq!(
            clip_caret(bottom, viewport),
            Some(Rectangle::new(Point::new(42.0, 92.0), Size::new(0.0, 8.0)))
        );
        // Zero-height horizontal caret straddling left edge.
        let left = Rectangle::new(Point::new(-5.0, 20.0), Size::new(15.0, 0.0));
        assert_eq!(
            clip_caret(left, viewport),
            Some(Rectangle::new(Point::new(0.0, 20.0), Size::new(10.0, 0.0)))
        );
        // Completely outside viewport on X.
        let outside = Rectangle::new(Point::new(250.0, 10.0), Size::new(0.0, 16.0));
        assert_eq!(clip_caret(outside, viewport), None);
    }
}
