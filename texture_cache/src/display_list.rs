//! What a layer's content draws, kept: a display list a renderer captures
//! while the content is drawn, and replays — live at the layer's place, into
//! a texture, or into the tiles of content too large for one — without the
//! widget being visited again.
//!
//! iced's renderer calls carry their payloads by value or by handle, and
//! almost all of them can be kept and drawn again. Two cannot: a text
//! editor's buffer and a canvas's geometry are handed over by reference or
//! moved without a way to copy them. A list that met either is not
//! replayable, and its layer keeps recording a texture by drawing its
//! content.

use std::any::Any;
use std::rc::Rc;

use iced_core::{Background, Color, Point, Rectangle, Transformation, image, renderer, text};
use iced_graphics::mesh;

use iced_animate::transform::Transform;

use crate::context::ContextPlane;
use crate::record::{Composite, Frost, FrostedSnapshotInput};
use crate::texture_cache::TextureCache;

/// One captured renderer call.
#[derive(Debug, Clone)]
pub(crate) enum Command<P, F> {
    StartLayer(Rectangle),
    StartStackingLayer(Rectangle),
    EndLayer,
    StartTransformation(Transformation),
    EndTransformation,
    Quad(renderer::Quad, Background),
    Paragraph(P, Point, Color, Rectangle),
    Text(text::Text<String, F>, Point, Color, Rectangle),
    Raw(iced_graphics::text::Raw),
    Mesh(mesh::Mesh),
    MeshCache(mesh::Cache),
    #[cfg(feature = "svg")]
    Svg(iced_core::Svg, Rectangle, Rectangle),
    #[allow(dead_code)] // the wgpu half without `image` never captures one
    Image(image::Image<image::Handle>, Rectangle, Rectangle),
    Cached(TextureCache, Rectangle, Rectangle, Rectangle, Composite),
    Frosted(
        TextureCache,
        Rectangle,
        Rectangle,
        Transform,
        f32,
        Frost,
        bool,
    ),
    FrostedSnapshot(
        FrostedSnapshotInput,
        Rectangle,
        Rectangle,
        Transform,
        f32,
        Frost,
    ),
    Context(Vec<ContextPlane>, Rectangle),
    Gradient(crate::GradientPaint, crate::GradientCache),
    Decoration(crate::DecorationPaint, crate::DecorationCache),
    BoxShadow(
        crate::shadow_paint::ShadowPaint,
        crate::shadow_paint::ShadowCache,
    ),
}

/// Completed payload stored inside a [`DisplayList`] captured by one of this
/// crate's renderers.
#[derive(Debug, Clone)]
pub(crate) struct CapturedPayload<P, F> {
    pub(crate) backend: crate::Backend,
    pub(crate) direct_reader: bool,
    pub(crate) commands: Vec<Command<P, F>>,
}

/// A display list being captured, or captured.
#[derive(Debug, Clone)]
pub(crate) struct Captured<P, F> {
    pub(crate) commands: Vec<Command<P, F>>,
    /// Whether every call could be kept.
    pub(crate) replayable: bool,
    /// Whether any replayed nested list or command directly reads a source.
    pub(crate) direct_reader: bool,
}

impl<P, F> Default for Captured<P, F> {
    fn default() -> Self {
        Self {
            commands: Vec::new(),
            replayable: true,
            direct_reader: false,
        }
    }
}

/// What a layer's content drew, kept to be drawn again: see the module.
/// A renderer identifies compatible lists by its private payload type.
#[derive(Clone)]
pub struct DisplayList {
    payload: Option<Rc<dyn Any>>,
    direct_reader: bool,
}

impl std::fmt::Debug for DisplayList {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DisplayList").finish_non_exhaustive()
    }
}

impl DisplayList {
    /// Keeps a complete recording. A backend-specific payload type lets
    /// another renderer recognize an incompatible list before drawing.
    /// Cloning a list shares the payload.
    pub(crate) fn from_payload<T: 'static>(payload: T) -> Self {
        Self {
            payload: Some(Rc::new(payload)),
            direct_reader: false,
        }
    }

    /// A capture encountered an operation it could not retain. Replaying
    /// this list must leave the destination untouched.
    pub(crate) fn unreplayable() -> Self {
        Self {
            payload: None,
            direct_reader: false,
        }
    }

    /// Borrows a complete recording of the requested type. Returns
    /// `None` for an incomplete recording or an incompatible payload.
    pub(crate) fn payload<T: 'static>(&self) -> Option<&T> {
        self.payload.as_ref()?.downcast_ref()
    }

    /// Whether every call could be kept, so that the list can stand in for
    /// the content on its originating backend.
    #[must_use]
    pub fn is_replayable(&self) -> bool {
        self.payload.is_some()
    }

    /// Explicit directly authored read operations; cached descendants do
    /// not make their ordinary recording ancestors reader-derived.
    pub(crate) fn directly_reads(&self) -> bool {
        self.direct_reader
    }
}

impl<P: 'static, F: 'static> Captured<P, F> {
    pub(crate) fn finish(self, backend: crate::Backend) -> DisplayList {
        let direct_reader = self.direct_reader
            || self.commands.iter().any(|command| match command {
                Command::Frosted(..) | Command::FrostedSnapshot(..) => true,
                Command::Context(planes, _) => planes.iter().any(|plane| plane.glass.is_some()),
                _ => false,
            });
        let mut list = if self.replayable {
            DisplayList::from_payload(CapturedPayload {
                backend,
                direct_reader,
                commands: self.commands,
            })
        } else {
            DisplayList::unreplayable()
        };
        list.direct_reader = direct_reader;
        list
    }
}
