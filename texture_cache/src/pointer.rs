//! Positions embedded in input events. A batch of events can share a cursor,
//! and a captured drag can still receive moves while the cursor is unavailable.

use iced_core::{Event, Point, Vector, mouse, touch};

#[derive(Debug, Clone, Copy)]
pub(crate) enum Pointer {
    Mouse,
    Press(touch::Finger),
    Move(touch::Finger),
    Lift(touch::Finger),
    Lost(touch::Finger),
}

impl Pointer {
    pub(crate) fn read(event: &Event) -> Option<(Self, Point)> {
        match *event {
            Event::Mouse(mouse::Event::CursorMoved { position }) => Some((Self::Mouse, position)),
            Event::Touch(touch::Event::FingerPressed { id, position }) => {
                Some((Self::Press(id), position))
            }
            Event::Touch(touch::Event::FingerMoved { id, position }) => {
                Some((Self::Move(id), position))
            }
            Event::Touch(touch::Event::FingerLifted { id, position }) => {
                Some((Self::Lift(id), position))
            }
            Event::Touch(touch::Event::FingerLost { id, position }) => {
                Some((Self::Lost(id), position))
            }
            _ => None,
        }
    }

    pub(crate) fn at(self, position: Point) -> Event {
        match self {
            Self::Mouse => Event::Mouse(mouse::Event::CursorMoved { position }),
            Self::Press(id) => Event::Touch(touch::Event::FingerPressed { id, position }),
            Self::Move(id) => Event::Touch(touch::Event::FingerMoved { id, position }),
            Self::Lift(id) => Event::Touch(touch::Event::FingerLifted { id, position }),
            Self::Lost(id) => Event::Touch(touch::Event::FingerLost { id, position }),
        }
    }

    /// No point of this plane corresponds to the event. End an existing
    /// touch as a cancellation (iced requires a position even on loss).
    /// `CursorLeft` has no position and still lets a 3D member receive its hit.
    pub(crate) fn outside(self, origin: Point) -> Event {
        match self {
            Self::Lift(id) | Self::Lost(id) => Self::Lost(id).at(origin),
            _ => Event::Mouse(mouse::Event::CursorLeft),
        }
    }
}

/// Translate the point carried by a mouse move or touch event.
#[must_use]
pub fn translate_pointer_event(event: &Event, by: Vector) -> Option<Event> {
    let (pointer, point) = Pointer::read(event)?;
    Some(pointer.at(point + by))
}
