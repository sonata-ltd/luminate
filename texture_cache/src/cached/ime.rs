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
        let rect = plane.bounds_of(self.source);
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
                .map_or(Some(area), |crop| crop.intersection(&area))?;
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

/// The shader warps each source row to a horizontal interval, with its
/// edges and height monotone. Include the row just reaching the anchor
/// when only part of the input rectangle is still drawn.
fn warped_area(genie: Genie, frame: Rectangle, area: Rectangle) -> Option<Rectangle> {
    let area = area.intersection(&frame)?;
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
    } else if let Some(area) = projected.and_then(|area| {
        if viewport.contains(area.position())
            && viewport.contains(Point::new(area.x + area.width, area.y + area.height))
        {
            Some(area)
        } else {
            area.intersection(&viewport)
        }
    }) {
        *cursor = area;
    } else {
        *local.input_method_mut() = InputMethod::Disabled;
    }
}
