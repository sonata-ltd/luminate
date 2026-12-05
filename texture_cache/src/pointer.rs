//! Positions embedded in input events. A batch of events can share a cursor,
//! and a captured drag can still receive moves while the cursor is unavailable.

use iced_core::{Event, Point, Vector, mouse, touch, window};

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

#[derive(Debug, Default)]
pub(crate) struct Captures(Vec<(Contact, TextureCacheId)>);

impl Captures {
    pub(crate) fn claim(&mut self, contact: Contact, owner: TextureCacheId) {
        self.0.retain(|(key, _)| *key != contact);
        self.0.push((contact, owner));
    }

    fn take(&mut self, contact: Contact) -> Option<TextureCacheId> {
        let index = self.0.iter().position(|(key, _)| *key == contact)?;
        Some(self.0.remove(index).1)
    }

    /// Hit-test a new press. Moves and the final sample follow its owner.
    pub(crate) fn route(&mut self, event: &Event) -> (Option<Contact>, Option<TextureCacheId>) {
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
