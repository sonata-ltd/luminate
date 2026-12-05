//! The scoped traversal context of the layer tree: which [`Layer`] a layer
//! is drawn or updated inside of.
//!
//! A layer's texture holds its own plane only: the layers inside its content
//! are its *members*, stored in its [`Node`] and composited from there. While
//! a layer draws its own content — into its texture, live, or to reach a
//! member whose texture needs recording — it pushes [`Frame::Exclude`]: a
//! layer reached there draws nothing into it; it records where it lies
//! (the translations and clips of the content between) and joins the
//! parent's members.
//!
//! Any other texture — a [`Pager`](crate::Pager)'s page, a content stack's —
//! is a [`Frame::Barrier`]: a layer inside it is drawn into it.
//!
//! The stack is thread-local because iced draws one widget tree on one
//! thread, re-entrantly. It owns nothing that outlives a traversal: each
//! frame is pushed and popped around one call, under a guard that pops on
//! unwinding too.
//!
//! [`Layer`]: crate::Layer

use std::cell::RefCell;
use std::rc::Rc;

use iced_animate::transform::Matrix3d;
use iced_core::{Point, Shell, Transformation};

use crate::cached::ime::Caret;

use crate::node::{Attachment, Node};
use crate::record::TextureRenderer;
use crate::texture_cache::TextureCacheId;

/// A layer drawing its own content, which the layers inside join.
#[derive(Debug, Clone)]
pub(crate) struct Parent {
    /// Its node.
    pub(crate) node: Rc<Node>,
    /// The renderer's transformation at the origin of its layout space.
    pub(crate) origin: Transformation,
    /// How many clip layers were open there.
    pub(crate) depth: usize,
    /// The perspective its members are seen through.
    pub(crate) perspective: Option<Matrix3d>,
}

impl Parent {
    /// Makes `member` a member of this layer, where the renderer stands now.
    pub(crate) fn join<R: TextureRenderer>(&self, member: &Rc<Node>, renderer: &R) {
        let to_parent = self.origin.inverse();
        // Every layer opened past the parent's depth is a clip, but those
        // that only stack (`TextureRenderer::with_stacking_layer`).
        let attachment = Attachment {
            relative: to_parent * renderer.transformation(),
            clip: renderer.clip_since(self.depth).map(|clip| clip * to_parent),
        };
        crate::discovery::note_join(
            &self.node,
            member,
            attachment.relative,
            renderer.raw_clips_since(self.depth),
        );
        if member.attachment.get() != attachment {
            member.attachment.set(attachment);
            self.node.changed();
            // What of it was noted in view earlier this frame went by where
            // it was attached before (the scene drawing it ahead of this
            // pass): that is not where it shows now. Its culled passes go by
            // what is noted from here on, from where it is attached now.
            let frame = renderer.frame();
            if member.visible.get().is_some_and(|(at, _)| at == frame) {
                member.visible.set(None);
            }
        }
        *member.parent.borrow_mut() = Rc::downgrade(&self.node);
        member.asked.set(0);
        self.node.members.borrow_mut().push(Rc::clone(member));
    }
}

/// How the content being drawn or updated relates to the layer around it.
#[derive(Debug, Clone)]
pub(crate) enum Frame {
    /// The content of a layer's own plane: the layers inside are members.
    Exclude(Parent),
    /// The content is recorded into some other texture, which draws the
    /// layers inside it.
    Barrier,
    /// A part of a layer's own plane drawn again (a tile, an area of its
    /// content): the layers inside are its members already, kept by the
    /// scene, and are neither drawn here nor joined again. It holds the
    /// renderer's transformation at the origin of the layer's layout space.
    Skip(Transformation),
    /// Around a layer's content during `update` and `mouse_interaction`:
    /// its perspective, and inside a 3D rendering context the plane the
    /// pointer is over.
    Updating {
        perspective: Option<Matrix3d>,
        hit: Option<PointerHits>,
        ime_shell: Option<usize>,
        caret: Option<Box<Caret>>,
    },
}

/// Which plane of a 3D rendering context the pointer is over, and where on
/// its box; `None` when it is over none.
pub(crate) type Hit = Option<(TextureCacheId, Point)>;

/// The current cursor and the independent sample carried by a positional
/// event can be over different planes of the context.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PointerHits {
    pub(crate) cursor: Hit,
    pub(crate) event: Option<(crate::pointer::Pointer, Hit)>,
}

/// How a layer is to draw itself, from the frame it is drawn in.
#[derive(Debug, Clone)]
pub(crate) enum Role {
    /// Not a member: drawn where it is reached, as any widget.
    Own,
    /// A member of the layer drawing its own content.
    Member(Parent),
    /// Inside a part of a layer's own plane drawn again: nothing to do.
    Skip,
}

thread_local! {
    static FRAMES: RefCell<Vec<Frame>> = const { RefCell::new(Vec::new()) };
    static READER_OWNERS: RefCell<Vec<Rc<Node>>> = const { RefCell::new(Vec::new()) };
}

/// Every Cached layout is an ownership boundary, including nested caches.
/// A fresh layout replaces declarations; it never accumulates stale readers.
pub(crate) fn with_reader_owner<R>(node: Rc<Node>, f: impl FnOnce() -> R) -> R {
    struct Pop;
    impl Drop for Pop {
        fn drop(&mut self) {
            READER_OWNERS.with(|owners| {
                let _ = owners.borrow_mut().pop();
            });
        }
    }
    node.reader_declarations.borrow_mut().clear();
    READER_OWNERS.with(|owners| owners.borrow_mut().push(node));
    let _guard = Pop;
    f()
}

pub(crate) fn declare_reader(declaration: crate::node::ReaderDeclaration) {
    READER_OWNERS.with(|owners| {
        if let Some(owner) = owners.borrow().last() {
            owner.reader_declarations.borrow_mut().push(declaration);
        }
    });
}

/// Runs `f` inside `frame`.
pub(crate) fn with_frame<R>(frame: Frame, f: impl FnOnce() -> R) -> R {
    /// Pops on the way out, unwinding included.
    struct Pop;

    impl Drop for Pop {
        fn drop(&mut self) {
            FRAMES.with(|frames| {
                let _ = frames.borrow_mut().pop();
            });
        }
    }

    FRAMES.with(|frames| frames.borrow_mut().push(frame));
    let _guard = Pop;
    f()
}

/// Keep full caret geometry only along the same shell's update traversal.
pub(crate) fn with_update_shell<Message>(
    mut frame: Frame,
    shell: &mut Shell<'_, Message>,
    update: impl FnOnce(&mut Shell<'_, Message>),
) -> Option<Caret> {
    if let Frame::Updating { ime_shell, .. } = &mut frame {
        *ime_shell = Some(std::ptr::from_ref(shell).addr());
    }
    with_frame(frame, || {
        update(shell);
        FRAMES.with(|frames| match frames.borrow_mut().last_mut() {
            Some(Frame::Updating { caret, .. }) => caret.take().map(|caret| *caret),
            _ => None,
        })
    })
}

/// Hand off the winning request to its enclosing layer. An intermediate
/// widget collecting requests in a private shell receives ordinary 2D bounds.
pub(crate) fn forward_caret<Message>(target: &Shell<'_, Message>, area: Caret) -> bool {
    FRAMES.with(|frames| match frames.borrow_mut().last_mut() {
        Some(Frame::Updating {
            ime_shell: Some(shell),
            caret,
            ..
        }) if *shell == std::ptr::from_ref(target).addr()
            && !target.input_method().is_enabled() =>
        {
            *caret = Some(Box::new(area));
            true
        }
        _ => false,
    })
}

/// The role of a layer drawn now.
pub(crate) fn role() -> Role {
    FRAMES.with(|frames| match frames.borrow().last() {
        Some(Frame::Exclude(parent)) => Role::Member(parent.clone()),
        Some(Frame::Skip(_)) => Role::Skip,
        _ => Role::Own,
    })
}

/// While a layer's own content is drawn into its texture: the map from the
/// renderer's current space into the layer's layout space (the space its
/// cache's regions are in), every translation, scroll and transformation
/// between included. `None` outside such a drawing (drawn live, or into
/// another texture), where no region of a layer's texture is known.
pub(crate) fn to_layer<R: TextureRenderer>(renderer: &R) -> Option<Transformation> {
    FRAMES.with(|frames| match frames.borrow().last() {
        Some(Frame::Exclude(parent)) => Some(parent.origin.inverse() * renderer.transformation()),
        Some(Frame::Skip(origin)) => Some(origin.inverse() * renderer.transformation()),
        _ => None,
    })
}

/// During `update` and `mouse_interaction`: the perspective of the layer
/// around, and the hit of the 3D rendering context it extends, if any.
pub(crate) fn updating() -> (Option<Matrix3d>, Option<PointerHits>) {
    FRAMES.with(|frames| match frames.borrow().last() {
        Some(Frame::Updating {
            perspective, hit, ..
        }) => (*perspective, *hit),
        _ => (None, None),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::texture_cache::TextureCache;

    #[test]
    fn a_layer_is_a_member_only_directly_inside_another() {
        assert!(matches!(role(), Role::Own));
        let parent = Parent {
            node: Node::new(TextureCache::new()),
            origin: Transformation::IDENTITY,
            depth: 0,
            perspective: None,
        };
        with_frame(Frame::Exclude(parent), || {
            assert!(matches!(role(), Role::Member(_)));
            with_frame(Frame::Barrier, || assert!(matches!(role(), Role::Own)));
        });
        assert!(matches!(role(), Role::Own));
    }

    #[test]
    fn a_panic_inside_a_frame_still_pops() {
        let result = std::panic::catch_unwind(|| {
            with_frame(Frame::Barrier, || panic!("boom"));
        });
        assert!(result.is_err());
        assert!(matches!(role(), Role::Own));
    }
}
