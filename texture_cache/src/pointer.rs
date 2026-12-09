//! Positions embedded in input events. A batch of events can share a cursor,
//! and a captured drag can still receive moves while the cursor is unavailable.

use std::cell::Cell;

use iced_core::{Event, Point, Rectangle, Transformation, Vector, mouse, touch, window};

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
#[derive(Debug)]
pub(crate) struct ClipContacts {
    captures: Captures<()>,
    event_to_content: Cell<Transformation>,
}

impl Default for ClipContacts {
    fn default() -> Self {
        Self {
            captures: Captures::default(),
            event_to_content: Cell::new(Transformation::IDENTITY),
        }
    }
}

impl ClipContacts {
    /// Records the transformation from incoming positional-event coordinates
    /// into this container's layout/content space (from the most recent draw).
    pub(crate) fn set_event_to_content(&self, transform: Transformation) {
        self.event_to_content.set(transform);
    }

    /// Routes `event` against `clip`, returning the event and cursor to forward
    /// together with any press [`Contact`] eligible to claim capture if a child
    /// captures the event.
    ///
    /// Outside `ButtonPressed` events are forwarded as-is with
    /// [`mouse::Cursor::Unavailable`] so focused children (such as
    /// `TextInput`) unfocus on clicks outside the clip without triggering
    /// clicks on clipped widgets.
    pub(crate) fn route<'e>(
        &mut self,
        event: &'e Event,
        cursor: mouse::Cursor,
        clip: Rectangle,
    ) -> (&'e Event, mouse::Cursor, Option<Contact>) {
        let (press, active) = self.captures.route(event);
        let hovered = clipped_cursor(cursor, clip);
        let event_to_content = self.event_to_content.get();
        let inside = match event {
            Event::Touch(touch::Event::FingerPressed { position, .. }) => {
                clip.contains(*position * event_to_content)
            }
            Event::Mouse(mouse::Event::ButtonPressed(_)) => {
                if cursor.is_over(clip) {
                    return (event, hovered, press);
                }
                return (event, mouse::Cursor::Unavailable, None);
            }
            Event::Mouse(mouse::Event::WheelScrolled { .. }) => cursor.is_over(clip),
            Event::Mouse(mouse::Event::CursorMoved { position })
            | Event::Touch(touch::Event::FingerMoved { position, .. }) => {
                if active.is_some() {
                    return (event, cursor, None);
                }
                clip.contains(*position * event_to_content)
            }
            // Deliver releases, cancellations, keyboard input and frame events
            // even when the clip is empty. An active drag's final release keeps
            // the unclipped cursor; hover otherwise follows the paint clip.
            _ => {
                return (event, if active.is_some() { cursor } else { hovered }, None);
            }
        };
        if inside {
            (event, hovered, press)
        } else {
            (
                &Event::Mouse(mouse::Event::CursorLeft),
                mouse::Cursor::Unavailable,
                None,
            )
        }
    }

    /// Commits a pending press returned by [`route`](Self::route) after a
    /// child has actually captured the event.
    pub(crate) fn claim(&mut self, contact: Contact) {
        self.captures.claim(contact, ());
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

    pub(crate) fn active_mouse(&self) -> Option<Owner> {
        self.0
            .iter()
            .rev()
            .find(|(key, _)| matches!(key, Contact::Mouse(_)))
            .map(|(_, owner)| *owner)
    }

    pub(crate) fn update_mouse(&mut self, owner: Owner) {
        if let Some((_, stored)) = self
            .0
            .iter_mut()
            .rev()
            .find(|(key, _)| matches!(key, Contact::Mouse(_)))
        {
            *stored = owner;
        }
    }

    pub(crate) fn update_touch(&mut self, id: touch::Finger, owner: Owner) {
        if let Some((_, stored)) = self
            .0
            .iter_mut()
            .find(|(key, _)| *key == Contact::Touch(id))
        {
            *stored = owner;
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use iced_core::Size;

    #[test]
    fn clip_contacts_forwards_outside_button_press_with_unavailable_cursor_and_does_not_overcapture()
     {
        let clip = Rectangle::new(Point::new(0.0, 0.0), Size::new(50.0, 50.0));
        let mut contacts = ClipContacts::default();
        let press = Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left));
        let move_outside = Event::Mouse(mouse::Event::CursorMoved {
            position: Point::new(80.0, 10.0),
        });

        // Outside ButtonPressed keeps the original event (not CursorLeft) with Unavailable cursor.
        let (routed, cursor, pending) = contacts.route(
            &press,
            mouse::Cursor::Available(Point::new(80.0, 10.0)),
            clip,
        );
        assert_eq!(*routed, press);
        assert_eq!(cursor, mouse::Cursor::Unavailable);
        assert!(pending.is_none());

        // Inside ButtonPressed returns a pending contact, but does NOT claim until committed.
        let (routed, cursor, pending) = contacts.route(
            &press,
            mouse::Cursor::Available(Point::new(10.0, 10.0)),
            clip,
        );
        assert_eq!(*routed, press);
        assert_eq!(cursor, mouse::Cursor::Available(Point::new(10.0, 10.0)));
        assert!(pending.is_some());

        // Without calling `claim`, an outside move is NOT routed as an active capture.
        let (routed, cursor, _) = contacts.route(
            &move_outside,
            mouse::Cursor::Available(Point::new(80.0, 10.0)),
            clip,
        );
        assert_eq!(*routed, Event::Mouse(mouse::Event::CursorLeft));
        assert_eq!(cursor, mouse::Cursor::Unavailable);

        // Once claimed, an outside move IS routed as an active drag capture.
        let (_, _, pending) = contacts.route(
            &press,
            mouse::Cursor::Available(Point::new(10.0, 10.0)),
            clip,
        );
        contacts.claim(pending.expect("pending press"));
        let (routed, cursor, _) = contacts.route(
            &move_outside,
            mouse::Cursor::Available(Point::new(80.0, 10.0)),
            clip,
        );
        assert_eq!(*routed, move_outside);
        assert_eq!(cursor, mouse::Cursor::Available(Point::new(80.0, 10.0)));
    }
}
