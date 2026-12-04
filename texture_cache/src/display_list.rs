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
}

/// A display list being captured, or captured.
#[derive(Debug, Clone)]
pub(crate) struct Captured<P, F> {
    pub(crate) commands: Vec<Command<P, F>>,
    /// Whether every call could be kept.
    pub(crate) replayable: bool,
}

impl<P, F> Default for Captured<P, F> {
    fn default() -> Self {
        Self {
            commands: Vec::new(),
            replayable: true,
        }
    }
}

/// What a layer's content drew, kept to be drawn again: see the module.
/// Opaque; only the renderer that captured it can replay it.
#[derive(Clone)]
pub struct DisplayList {
    pub(crate) list: Rc<dyn Any>,
    replayable: bool,
    direct_reader: bool,
}

impl std::fmt::Debug for DisplayList {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DisplayList").finish_non_exhaustive()
    }
}

impl DisplayList {
    /// Keeps `captured`.
    pub(crate) fn new<P: 'static, F: 'static>(captured: Captured<P, F>) -> Self {
        let direct_reader = captured.commands.iter().any(|command| match command {
            Command::Frosted(..) | Command::FrostedSnapshot(..) => true,
            Command::Context(planes, _) => planes.iter().any(|plane| plane.glass.is_some()),
            _ => false,
        });
        Self {
            replayable: captured.replayable,
            list: Rc::new(captured),
            direct_reader,
        }
    }

    /// The list, if it was captured by a renderer whose calls are `P`, `F`.
    pub(crate) fn get<P: 'static, F: 'static>(&self) -> Option<&Captured<P, F>> {
        self.list.downcast_ref()
    }

    /// Whether every call could be kept, so that the list can stand in for
    /// the content.
    #[must_use]
    pub fn is_replayable(&self) -> bool {
        self.replayable
    }

    /// Explicit directly authored read operations; cached descendants do
    /// not make their ordinary recording ancestors reader-derived.
    pub(crate) fn directly_reads(&self) -> bool {
        self.direct_reader
    }
}
