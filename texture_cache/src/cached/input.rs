//! Unified pointer, event, and drag-capture routing for flat and 3D
//! [`Layer`](super::Layer) subtrees.

use iced_animate::transform::Homography;
use iced_core::{Event, Point, Rectangle, mouse, renderer};

use crate::geometry;
use crate::layer_context::{self, CaptureRequest, Frame, Hit, PointerHits};
use crate::node as scene_node;
use crate::pointer::Pointer;
use crate::record::SnapshotRenderer;
use crate::renderer::Backend;
use crate::warp::Warp;

use super::geometry::inverse_viewport;
use super::{Layer, State};

pub(super) struct FlatClaim {
    pub(super) contact: crate::pointer::Contact,
    pub(super) point: Point,
}

pub(super) struct UpdateFrame {
    pub(super) cursor: mouse::Cursor,
    pub(super) event: Option<Event>,
    pub(super) viewport: Rectangle,
    pub(super) frame: Frame,
    pub(super) claim: Option<CaptureRequest>,
    pub(super) flat_claim: Option<FlatClaim>,
}

impl<Message, Theme, Renderer> Layer<'_, Message, Theme, Renderer>
where
    Renderer: renderer::Renderer + SnapshotRenderer,
{
    /// The pointer as this layer's own content sees it inside a 3D
    /// rendering context whose pointer is over `hit`: on its box where it is
    /// over this layer's plane, nowhere otherwise.
    fn hit_cursor(
        &self,
        levitating: bool,
        hit: Hit,
        captured: bool,
        bounds: Rectangle,
        backend: Backend,
    ) -> mouse::Cursor {
        let effects = self.visual_effects();
        match hit {
            Some((id, local))
                if id == self.own_cache().id()
                    && (captured
                        || (effects.hit_test_clip_path(bounds, local)
                            && (self.is_morphing()
                                || effects.clips_corners_in_warp_destination(backend)
                                || effects.hit_test_local(bounds, local)))) =>
            {
                if levitating {
                    mouse::Cursor::Levitating(local)
                } else {
                    mouse::Cursor::Available(local)
                }
            }
            _ => mouse::Cursor::Unavailable,
        }
    }

    /// The cursor this layer's content sees, and the frame its content is
    /// updated in, from the frame this layer is updated in.
    #[allow(clippy::too_many_lines)]
    pub(super) fn update_frame(
        &self,
        state: &State,
        cursor: mouse::Cursor,
        event: Option<&Event>,
        bounds: Rectangle,
        viewport: Rectangle,
        renderer: &Renderer,
    ) -> UpdateFrame {
        let (perspective, inherited_hits) = layer_context::updating();
        self.set_inherited_perspective(if inherited_hits.is_some() {
            None
        } else {
            perspective
        });
        let preserves = self.preserves();
        let event_to_content = state.event_to_content.get();
        let hits = inherited_hits.or_else(|| {
            preserves
                .then(|| PointerHits::new(&state.node, cursor, event, viewport, event_to_content))
        });
        // An ungrouped flat layer still paints its members as separate
        // planes. A group or an isolated backdrop root is itself the hit
        // plane, so its members receive the local cursor and event.
        let frame = Frame::Updating {
            perspective: self.perspective_matrix(bounds),
            hit: hits
                .as_ref()
                .filter(|_| {
                    !self.grouped()
                        && !state.node.picture.get().is_some_and(|picture| {
                            scene_node::isolates_backdrop_reads(&state.node, &picture)
                        })
                })
                .cloned(),
            ime_shell: None,
            caret: None,
        };
        if let Some(hits) = hits {
            let local_viewport = if let Some(capture) = hits.capture_plane(self.own_cache().id()) {
                inverse_viewport(
                    hits.viewport,
                    bounds,
                    capture.transform.flatten(),
                    None,
                    capture.warp.map_or(Warp::None, |w| w.warp),
                    renderer.backend(),
                )
            } else {
                let transform = self.flat_map(bounds, renderer.scale_factor());
                inverse_viewport(
                    hits.viewport,
                    bounds,
                    transform,
                    self.morph_frame(bounds),
                    self.warp(),
                    renderer.backend(),
                )
            };
            let event = hits.event_for(self.own_cache().id(), bounds.position());
            let captured = hits.is_captured(self.own_cache().id());
            let claim = hits
                .press
                .filter(|press| press.target == self.own_cache().id());
            UpdateFrame {
                cursor: self.hit_cursor(
                    hits.levitating,
                    hits.cursor,
                    captured,
                    bounds,
                    renderer.backend(),
                ),
                event,
                viewport: local_viewport,
                frame,
                claim,
                flat_claim: None,
            }
        } else {
            let transform = self.flat_map(bounds, renderer.scale_factor());
            let local_viewport = inverse_viewport(
                viewport,
                bounds,
                transform,
                self.morph_frame(bounds),
                self.warp(),
                renderer.backend(),
            );
            let map = |cursor| self.content_cursor(cursor, bounds, transform, state, renderer);
            let map_captured = |point: Point, fallback: Point| {
                self.content_point_unconstrained(point, bounds, transform, renderer)
                    .unwrap_or(fallback)
            };
            let (press, captured_last) = event.map_or((None, None), |event| {
                state.flat_captures.borrow_mut().route(event)
            });
            let active_mouse = match event {
                Some(Event::Mouse(
                    mouse::Event::CursorMoved { .. } | mouse::Event::ButtonReleased(_),
                )) => captured_last,
                None | Some(Event::Window(_)) => state.flat_captures.borrow().active_mouse(),
                _ => None,
            };
            let local = if let Some(fallback) = active_mouse {
                match cursor {
                    mouse::Cursor::Available(point) => {
                        mouse::Cursor::Available(map_captured(point, fallback))
                    }
                    mouse::Cursor::Levitating(point) => {
                        mouse::Cursor::Levitating(map_captured(point, fallback))
                    }
                    mouse::Cursor::Unavailable => mouse::Cursor::Unavailable,
                }
            } else {
                map(cursor)
            };
            let mut flat_claim = None;
            let mapped_event = event.and_then(Pointer::read).map(|(pointer, point)| {
                let content_point = point * event_to_content;
                if let Some(fallback) = captured_last {
                    let p = map_captured(content_point, fallback);
                    match pointer {
                        Pointer::Mouse => state.flat_captures.borrow_mut().update_mouse(p),
                        Pointer::Move(id) => state.flat_captures.borrow_mut().update_touch(id, p),
                        Pointer::Press(_) | Pointer::Lift(_) | Pointer::Lost(_) => {}
                    }
                    pointer.at(p)
                } else {
                    let position = if cursor.land().position() == Some(content_point) {
                        local.land().position()
                    } else {
                        map(mouse::Cursor::Available(content_point)).position()
                    };
                    if let (Some(contact), Some(p)) = (press, position) {
                        flat_claim = Some(FlatClaim { contact, point: p });
                    }
                    position.map_or_else(|| pointer.outside(bounds.position()), |p| pointer.at(p))
                }
            });
            if flat_claim.is_none()
                && let (Some(contact), Some(p)) = (press, local.land().position())
            {
                flat_claim = Some(FlatClaim { contact, point: p });
            }
            UpdateFrame {
                cursor: local,
                event: mapped_event,
                viewport: local_viewport,
                frame,
                claim: None,
                flat_claim,
            }
        }
    }

    /// The cursor as the content sees it: back through the affine
    /// transform, then through the morph or whatever warp is actually being
    /// drawn, so a press lands on the pixel it was aimed at and collapsed
    /// content is not clickable where it used to be. The shader draws the genie
    /// itself; the software backend, and content too large for a texture
    /// on either, draw the affine approximation.
    pub(super) fn content_cursor(
        &self,
        cursor: mouse::Cursor,
        bounds: Rectangle,
        transform: Homography,
        state: &State,
        renderer: &Renderer,
    ) -> mouse::Cursor {
        // Under perspective the pointer finds only what is drawn: the part of
        // the drawn quad in front of the cut at the eye's plane, the one
        // condition both renderers draw by (see `Homography::is_in_front`).
        let cursor = if transform.to_affine().is_some() {
            cursor
        } else {
            let drawn = self.drawn_quad(state, bounds, renderer.scale_factor());
            match cursor {
                mouse::Cursor::Available(point) | mouse::Cursor::Levitating(point)
                    if !transform.is_in_front(drawn, point) =>
                {
                    mouse::Cursor::Unavailable
                }
                cursor => cursor,
            }
        };
        let cursor = geometry::map_cursor_through(cursor, transform);

        let morph = self.morph_frame(bounds);
        let effects = self.visual_effects();
        let destination_warp_corners =
            morph.is_none() && effects.clips_corners_in_warp_destination(renderer.backend());
        let local_cursor = if let Some(morph) = morph {
            let map = |point| {
                let in_shape = morph.radius <= 0.0
                    || geometry::point_in_rounded_rect(point, morph.frame, [morph.radius; 4]);
                in_shape.then(|| morph.source_point(point)).flatten()
            };
            match cursor {
                mouse::Cursor::Available(point) => {
                    map(point).map_or(mouse::Cursor::Unavailable, mouse::Cursor::Available)
                }
                mouse::Cursor::Levitating(point) => {
                    map(point).map_or(mouse::Cursor::Unavailable, mouse::Cursor::Levitating)
                }
                mouse::Cursor::Unavailable => mouse::Cursor::Unavailable,
            }
        } else if destination_warp_corners {
            // Unfiltered Wgpu genie rounds corners in destination space
            // (`warp.wgsl`) and skips the source-space `coverage()` mask.
            self.warp()
                .map_cursor_with_corners(bounds, effects.corners, cursor)
        } else {
            let exact = renderer.backend() == Backend::Wgpu;
            self.warp().map_cursor(exact, bounds, cursor)
        };

        let hits = |point: Point| {
            if morph.is_some() || destination_warp_corners {
                effects.hit_test_clip_path(bounds, point)
            } else {
                effects.hit_test_local(bounds, point)
            }
        };
        match local_cursor {
            mouse::Cursor::Available(point) if !hits(point) => mouse::Cursor::Unavailable,
            mouse::Cursor::Levitating(point) if !hits(point) => mouse::Cursor::Unavailable,
            other => other,
        }
    }

    /// Unconstrained inverse mapping for an active drag capture on a flat
    /// transformed, morphed, warped, or perspective layer.
    pub(super) fn content_point_unconstrained(
        &self,
        point: Point,
        bounds: Rectangle,
        transform: Homography,
        renderer: &Renderer,
    ) -> Option<Point> {
        let local = if let Some(affine) = transform.to_affine() {
            let mapped = affine.inverse()?.map_point(point);
            (mapped.x.is_finite() && mapped.y.is_finite()).then_some(mapped)?
        } else {
            transform.inverse()?.map_point(point)?
        };
        if let Some(morph) = self.morph_frame(bounds) {
            return morph.source_point_unconstrained(local);
        }
        let exact = renderer.backend() == Backend::Wgpu;
        self.warp().source_point_unconstrained(exact, bounds, local)
    }
}
