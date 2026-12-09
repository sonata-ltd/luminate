//! The scene's frame context: what the drawing of a frame on this thread is
//! in the middle of. One value, [`Frame`], holds every piece of that state;
//! each piece is set for the length of a call and restored when it returns
//! or unwinds ([`scoped`], [`pushed`]), so nothing outlives the drawing that
//! set it.
//!
//! It is per thread, not passed as a parameter, because nothing else is
//! shared by a drawing and the recordings nested in it: iced's
//! `Widget::draw(&self, .., renderer, ..)` carries no context of ours, and
//! every record runs its content on a fresh nested renderer
//! (`record_in_grid`). A window's frame is drawn on one thread, so the
//! thread is the frame.
//!
//! What is process-global instead, and why:
//! - identity counters (`TextureCacheId`, `NodeId`, sampling families,
//!   filtered versions, stamps that never repeat, comparison tags): an
//!   identity must not repeat across threads or windows;
//! - the scene epoch (`tree::SCENE_EPOCH`): any change, on any thread, can
//!   make a group surface's evidence stale;
//! - publication domains and their directory: they connect renderers on
//!   different threads by design;
//! - caches of pure results (filter plans, the CRC table) and test hooks.

use std::cell::{Cell, RefCell};

use iced_animate::transform::Homography;

use super::glass::{Active, Dep};
use crate::texture_cache::TextureCacheId;

/// See the module.
pub(super) struct Frame {
    /// The scene is planned rather than drawn (`tiles::plan`).
    pub(super) planning: Cell<bool>,
    /// Which planning pass this is, so each node's wanted tiles are those of
    /// the latest.
    pub(super) plan: Cell<u64>,
    /// While a surface tile's members are planned: the device pixels per
    /// unit they will be recorded at (the tile's texels per unit), which the
    /// renderer, not recording, does not say.
    pub(super) plan_scale: Cell<Option<f32>>,
    /// How many backdrop captures are being drawn: a pane over a named
    /// source drawn inside one keeps its backdrop as it was last drawn.
    pub(super) capturing: Cell<u32>,
    /// The placement of every recording being drawn by an owner that knows
    /// where it will composite it: the texture recorded, and the map from
    /// its logical target's grid to the window's logical pixels, through
    /// this frame's owner composite. Innermost last. The same for every
    /// window of one target, so a reader inside is placed alike whatever
    /// tile it is in.
    pub(super) placements: RefCell<Vec<(TextureCacheId, Homography)>>,
    /// The recordings running now, innermost last (`glass::recording`).
    pub(super) recordings: RefCell<Vec<Active>>,
    /// The glass each collecting recording has drawn so far, innermost last
    /// (`glass::collecting`).
    pub(super) collected: RefCell<Vec<(TextureCacheId, Vec<Dep>)>>,
    /// Above zero inside `tree::quietly`.
    pub(super) quiet: Cell<u32>,
}

thread_local! {
    static FRAME: Frame = const {
        Frame {
            planning: Cell::new(false),
            plan: Cell::new(0),
            plan_scale: Cell::new(None),
            capturing: Cell::new(0),
            placements: RefCell::new(Vec::new()),
            recordings: RefCell::new(Vec::new()),
            collected: RefCell::new(Vec::new()),
            quiet: Cell::new(0),
        }
    };
}

/// Runs `f` with this thread's frame context.
pub(super) fn frame<T>(f: impl FnOnce(&Frame) -> T) -> T {
    FRAME.with(f)
}

/// Whether the scene is being planned rather than drawn.
pub(super) fn planning() -> bool {
    frame(|frame| frame.planning.get())
}

/// How many backdrop captures are being drawn.
pub(super) fn capturing() -> u32 {
    frame(|frame| frame.capturing.get())
}

/// Runs `f` with the cell `field` picks set to `value`, restoring the value
/// before when `f` returns or unwinds.
pub(super) fn scoped<T: Copy + 'static, R>(
    field: fn(&Frame) -> &Cell<T>,
    value: T,
    f: impl FnOnce() -> R,
) -> R {
    struct Restore<T: Copy + 'static> {
        field: fn(&Frame) -> &Cell<T>,
        before: T,
    }
    impl<T: Copy + 'static> Drop for Restore<T> {
        fn drop(&mut self) {
            let _ = FRAME.try_with(|frame| (self.field)(frame).set(self.before));
        }
    }
    let before = frame(|frame| field(frame).replace(value));
    let _restore = Restore { field, before };
    f()
}

/// Runs `f` with `item` pushed on the stack `field` picks, popping it when
/// `f` returns or unwinds.
pub(super) fn pushed<T: 'static, R>(
    field: fn(&Frame) -> &RefCell<Vec<T>>,
    item: T,
    f: impl FnOnce() -> R,
) -> R {
    struct Pop<T: 'static>(fn(&Frame) -> &RefCell<Vec<T>>);
    impl<T: 'static> Drop for Pop<T> {
        fn drop(&mut self) {
            let _ = FRAME.try_with(|frame| (self.0)(frame).borrow_mut().pop());
        }
    }
    frame(|frame| field(frame).borrow_mut().push(item));
    let _pop = Pop(field);
    f()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scoped_values_and_pushes_are_undone_on_unwind() {
        let unwound = std::panic::catch_unwind(|| {
            scoped(
                |frame| &frame.capturing,
                3,
                || {
                    pushed(
                        |frame| &frame.placements,
                        (crate::TextureCache::new().id(), Homography::IDENTITY),
                        || {
                            assert_eq!(capturing(), 3);
                            panic!("unwind inside the frame context");
                        },
                    )
                },
            )
        });
        assert!(unwound.is_err());
        assert_eq!(capturing(), 0);
        assert!(frame(|frame| frame.placements.borrow().is_empty()));
    }
}
