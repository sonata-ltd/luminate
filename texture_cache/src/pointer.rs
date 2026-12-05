//! Positions embedded in input events. A batch of events can share a cursor,
//! and a captured drag can still receive moves while the cursor is unavailable.

use iced_core::{Event, Point, Rectangle, Vector, mouse, touch, window};

use crate::texture_cache::TextureCacheId;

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

/// Presses that can start independent drags inside one 3D context.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Contact {
    Mouse(mouse::Button),
    Touch(touch::Finger),
}

/// The cursor presented to a child for hover and drawing.
pub(crate) fn clipped_cursor(cursor: mouse::Cursor, clip: Rectangle) -> mouse::Cursor {
    if cursor.land().is_over(clip) {
        cursor
    } else {
        mouse::Cursor::Unavailable
    }
}

/// Contacts that started inside a container's paint clip. Their positional
/// samples must keep reaching children when a drag crosses the clip edge.
#[derive(Debug, Default)]
pub(crate) struct ClipContacts(Captures<()>);

impl ClipContacts {
    pub(crate) fn route<'e>(
        &mut self,
        event: &'e Event,
        cursor: mouse::Cursor,
        clip: Rectangle,
    ) -> (&'e Event, mouse::Cursor) {
        let (press, active) = self.0.route(event);
        let hovered = clipped_cursor(cursor, clip);
        let inside = match event {
            Event::Touch(touch::Event::FingerPressed { position, .. }) => clip.contains(*position),
            Event::Mouse(mouse::Event::ButtonPressed(_) | mouse::Event::WheelScrolled { .. }) => {
                cursor.is_over(clip)
            }
            Event::Mouse(mouse::Event::CursorMoved { position })
            | Event::Touch(touch::Event::FingerMoved { position, .. }) => {
                if active.is_some() {
                    return (event, cursor);
                }
                clip.contains(*position)
            }
            // Deliver releases, cancellations, keyboard input and frame events
            // even when the clip is empty. Hover still follows the paint clip.
            _ => return (event, hovered),
        };
        if inside {
            if let Some(press) = press {
                self.0.claim(press, ());
            }
            (event, hovered)
        } else {
            (
                &Event::Mouse(mouse::Event::CursorLeft),
                mouse::Cursor::Unavailable,
            )
        }
    }
}

#[derive(Debug)]
pub(crate) struct Captures<Owner = TextureCacheId>(Vec<(Contact, Owner)>);

impl<Owner> Default for Captures<Owner> {
    fn default() -> Self {
        Self(Vec::new())
    }
}

impl<Owner: Copy> Captures<Owner> {
    pub(crate) fn claim(&mut self, contact: Contact, owner: Owner) {
        self.0.retain(|(key, _)| *key != contact);
        self.0.push((contact, owner));
    }

    fn take(&mut self, contact: Contact) -> Option<Owner> {
        let index = self.0.iter().position(|(key, _)| *key == contact)?;
        Some(self.0.remove(index).1)
    }

    /// Hit-test a new press. Moves and the final sample follow its owner.
    pub(crate) fn route(&mut self, event: &Event) -> (Option<Contact>, Option<Owner>) {
        let press = match *event {
            Event::Mouse(mouse::Event::ButtonPressed(button)) => Contact::Mouse(button),
            Event::Touch(touch::Event::FingerPressed { id, .. }) => Contact::Touch(id),
            Event::Mouse(mouse::Event::CursorMoved { .. }) => {
                let owner = self
                    .0
                    .iter()
                    .rev()
                    .find(|(key, _)| matches!(key, Contact::Mouse(_)));
                return (None, owner.map(|(_, id)| *id));
            }
            Event::Touch(touch::Event::FingerMoved { id, .. }) => {
                let owner = self.0.iter().find(|(key, _)| *key == Contact::Touch(id));
                return (None, owner.map(|(_, id)| *id));
            }
            Event::Mouse(mouse::Event::ButtonReleased(button)) => {
                return (None, self.take(Contact::Mouse(button)));
            }
            Event::Touch(
                touch::Event::FingerLifted { id, .. } | touch::Event::FingerLost { id, .. },
            ) => return (None, self.take(Contact::Touch(id))),
            Event::Window(window::Event::Unfocused) => {
                self.0.clear();
                return (None, None);
            }
            _ => return (None, None),
        };
        self.take(press);
        (Some(press), None)
    }
}

/// Translate the point carried by a mouse move or touch event.
#[must_use]
pub fn translate_pointer_event(event: &Event, by: Vector) -> Option<Event> {
    let (pointer, point) = Pointer::read(event)?;
    Some(pointer.at(point + by))
}
