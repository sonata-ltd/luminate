//! Settling frames: one more frame after a frame drew something soft-edged
//! because it moved, so that a window at rest shows it crisp.
//!
//! A widget may draw by what it drew before: a [`Shape`](crate::widget::Shape)
//! snaps its quad to the device grid only when its box is where its last
//! draw put it, so a draw after its box changed is soft-edged. The frame
//! after shows it crisp, but an idle window has no frame after. Such a
//! widget asks for one itself: [`ask`] from `update`, on the
//! `RedrawRequested` whose draw is by history.
//!
//! An ask is a redraw request on the widget's shell, so it needs no root,
//! no registration and no hook in the application. It ends on its own:
//! the next frame finds the box where the last draw put it, draws it crisp
//! and asks for nothing.
//!
//! # Containers that observe their content
//!
//! A container that reads its content's redraw requests as changes (a
//! cached layer of `iced_texture_cache` records its content again when the
//! content asks for a frame) must not mistake a settling ask for one. It
//! runs the content's `update` inside [`capture`]: an ask made inside goes
//! to the capture instead of the shell, and the container passes on what
//! it needs with an [`ask`] of its own. Outside every capture, an ask is a
//! plain [`Shell::request_redraw`].
//!
//! # A layout that never rests
//!
//! A widget asks only when its box moved since its last draw. A layout that
//! moves on every drawn frame by itself (a widget that invalidates the
//! layout on every `RedrawRequested` and lands somewhere else each time)
//! therefore keeps asking, and the window keeps drawing, as it would with
//! an animation that never ends. That is a bug of the layout: fix the
//! widget that never rests.
//!
//! Whether a settling frame changes anything depends on the renderer:
//! [`quads_snap`] says whether the renderer drawing on this thread snaps
//! quads at all; a widget asks only when it does.

use std::cell::Cell;

use iced_core::Shell;

thread_local! {
    /// Inside a [`capture`]: what was asked for. `None` outside.
    static ASKED: Cell<Option<Asks>> = const { Cell::new(None) };
    /// Whether the renderer drawing on this thread draws a quad differently
    /// snapped and not (see [`set_quads_snap`]).
    static QUADS_SNAP: Cell<bool> = const { Cell::new(true) };
}

/// Why a settling frame is asked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Reason {
    /// What this frame draws soft-edged moved since it was last drawn.
    Moved,
    /// It is drawn for the first time. A layer of `iced_texture_cache`
    /// draws new content as drawn before (its warm-up), so inside one this
    /// needs no frame.
    New,
    /// A layer asks for itself (it records again, or is composited at
    /// rest, in the next frame): a layer around passes it on whatever it
    /// draws itself.
    Layer,
}

/// The settling frames asked for inside a [`capture`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Asks {
    /// For something that moved ([`Reason::Moved`]).
    pub moved: bool,
    /// For something drawn for the first time ([`Reason::New`]).
    pub new: bool,
    /// By a layer, for itself ([`Reason::Layer`]).
    pub layer: bool,
}

impl Asks {
    /// Whether anything was asked for.
    #[must_use]
    pub fn any(self) -> bool {
        self.moved || self.new || self.layer
    }
}

/// Asks for one more frame, a *settling frame*: this frame draws something
/// by its history (soft-edged because its box moved since its last draw,
/// or drawn for the first time) that the next frame draws at rest. Call it
/// from `update`, on the `RedrawRequested` whose draw is by history.
///
/// Inside a [`capture`] the ask goes to the capture; outside every capture
/// it is a [`Shell::request_redraw`] (see the module docs).
pub fn ask<Message>(shell: &mut Shell<'_, Message>, reason: Reason) {
    let captured = ASKED.with(|asked| {
        let Some(mut asks) = asked.get() else {
            return false;
        };
        match reason {
            Reason::Moved => asks.moved = true,
            Reason::New => asks.new = true,
            Reason::Layer => asks.layer = true,
        }
        asked.set(Some(asks));
        true
    });
    if !captured {
        shell.request_redraw();
    }
}

/// Runs `f` (a content's `update`) with its settling asks collected apart
/// from its shell, for the caller to pass on what of them it needs
/// ([`ask`]).
pub fn capture<R>(f: impl FnOnce() -> R) -> (R, Asks) {
    /// Puts back the asks around the capture, on unwind too.
    struct Restore(Option<Asks>);

    impl Drop for Restore {
        fn drop(&mut self) {
            ASKED.with(|asked| asked.set(self.0));
        }
    }

    let restore = Restore(ASKED.with(|asked| asked.replace(Some(Asks::default()))));
    let result = f();
    let inner = ASKED.with(Cell::get).unwrap_or_default();
    drop(restore);
    (result, inner)
}

/// Whether the renderer drawing on this thread draws a quad snapped to the
/// device grid differently from one that is not: if not, no settling frame
/// changes a pixel and none is asked for.
#[must_use]
pub fn quads_snap() -> bool {
    QUADS_SNAP.with(Cell::get) && iced_core::renderer::Quad::default().snap
}

/// Records whether the renderer drawing on this thread draws a quad
/// snapped to the device grid differently from one that is not (`true`
/// until said otherwise). A renderer that ignores `snap` calls it with
/// `false`.
pub fn set_quads_snap(snaps: bool) {
    QUADS_SNAP.with(|cell| cell.set(snaps));
}

/// Replaces this thread's quad-snapping flag with `snaps` and returns the
/// previous value, so scoped guards can restore it cleanly.
#[must_use]
pub fn replace_quads_snap(snaps: bool) -> bool {
    QUADS_SNAP.with(|cell| cell.replace(snaps))
}

/// Runs `f` with [`quads_snap`] set to `snaps`, restoring the previous value
/// when `f` returns or unwinds.
pub fn with_quads_snap<R>(snaps: bool, f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            QUADS_SNAP.with(|cell| cell.set(self.0));
        }
    }
    let _restore = Restore(replace_quads_snap(snaps));
    f()
}

#[cfg(test)]
mod tests {
    use super::{Asks, Reason, ask, capture, quads_snap, with_quads_snap};
    use iced_core::window::RedrawRequest;

    fn shell_asked(f: impl FnOnce(&mut iced_core::Shell<'_, ()>)) -> RedrawRequest {
        let mut messages = Vec::new();
        let mut shell = iced_core::Shell::new(&mut messages);
        f(&mut shell);
        shell.redraw_request()
    }

    #[test]
    fn an_ask_outside_every_capture_is_a_redraw_request() {
        for reason in [Reason::Moved, Reason::New, Reason::Layer] {
            assert_eq!(
                shell_asked(|shell| ask(shell, reason)),
                RedrawRequest::NextFrame
            );
        }
    }

    #[test]
    fn an_ask_inside_a_capture_goes_to_the_capture_not_the_shell() {
        let mut asks = Asks::default();
        let request = shell_asked(|shell| {
            ((), asks) = capture(|| ask(shell, Reason::Moved));
        });
        assert_eq!(request, RedrawRequest::Wait, "the shell saw nothing");
        assert_eq!(
            asks,
            Asks {
                moved: true,
                ..Asks::default()
            }
        );
        assert!(asks.any());
    }

    #[test]
    fn captures_nest_and_the_outer_one_sees_only_what_is_passed_on() {
        let mut messages: Vec<()> = Vec::new();
        let mut shell = iced_core::Shell::new(&mut messages);
        let ((inner, ()), outer) = capture(|| {
            let ((), inner) = capture(|| ask(&mut shell, Reason::New));
            // The inner container passes on a layer ask only.
            ask(&mut shell, Reason::Layer);
            (inner, ())
        });
        assert!(inner.new && !inner.layer);
        assert!(outer.layer && !outer.new);
        assert_eq!(shell.redraw_request(), RedrawRequest::Wait);
        // Outside again: asks reach the shell.
        ask(&mut shell, Reason::Moved);
        assert_eq!(shell.redraw_request(), RedrawRequest::NextFrame);
    }

    #[test]
    fn a_capture_unwound_past_is_closed() {
        let unwound = std::panic::catch_unwind(|| capture(|| panic!("unwinds")));
        assert!(unwound.is_err());
        assert_eq!(
            shell_asked(|shell| ask(shell, Reason::Moved)),
            RedrawRequest::NextFrame,
            "no capture is left open"
        );
    }

    #[test]
    fn the_quad_snapping_flag_is_scoped() {
        let before = quads_snap();
        let inside = with_quads_snap(false, quads_snap);
        assert!(!inside);
        assert_eq!(quads_snap(), before);
        let unwound = std::panic::catch_unwind(|| with_quads_snap(false, || panic!("unwinds")));
        assert!(unwound.is_err());
        assert_eq!(quads_snap(), before, "restored on unwind too");
    }
}
