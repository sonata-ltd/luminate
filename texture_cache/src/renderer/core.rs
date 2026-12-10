//! Shared renderer state, layer tracking, diagnostics helpers, and display-list replay.

use iced_animate::transform::Affine;
use iced_core::renderer;
use iced_core::{Background, Point, Rectangle, Size, Transformation, Vector, image, text};
use iced_graphics::mesh;

use crate::record::{SnapshotRenderer, TextureRenderer};
use crate::texture_cache::TextureCache;

use super::{QUADS, UNSNAPPED};

/// A layer or transformation opened and not yet handed to the backend.
///
/// A layer reaches the backend only once something is drawn inside it, so
/// the backend never holds an empty layer. On `iced_wgpu` an empty layer can
/// misplace others: `iced_graphics::layer::Stack::merge` skips empty layers
/// while scanning down for a run of mergeable ones, and then merges the run
/// into the layer *above* the lowest one it accepted
/// (`target_index = current` before `current -= 1`) — when that is a
/// skipped empty layer, the run takes on that empty layer's bounds. A live
/// replay whose content opened an empty clip layer (iced's `Stack` opens one
/// per child; a member draws nothing in place) put the composites after it
/// into that layer: cut to its rectangle, or not drawn at all. With no empty
/// layers, the run lands in a layer of its own bounds, in order. Eliding an
/// empty layer changes nothing drawn: it holds nothing.
#[derive(Debug, Clone, Copy)]
pub(super) enum Opening {
    Layer(Rectangle),
    Transformation(Transformation),
}

/// The stack of transformations the renderer is inside, each entry composed
/// with the ones before it, as iced's own layer stack composes them.
///
/// `iced_wgpu` and `iced_tiny_skia` fold these into what they draw but never
/// hand them back, and a composite needs them: the placement a pane of glass
/// samples its source by must be where the source actually landed on screen,
/// scrolled and translated by every ancestor, not merely moved by the
/// transform passed with the composite.
#[derive(Debug, Default, Clone)]
pub(super) struct Transformations(
    pub(super) Vec<Transformation>,
    pub(super) Vec<Transformation>,
);

impl Transformations {
    /// Every inherited transformation, composed; identity at the root.
    pub(super) fn current(&self) -> Transformation {
        self.0.last().copied().unwrap_or(Transformation::IDENTITY)
    }

    pub(super) fn push(&mut self, transformation: Transformation) {
        let composed = self.current() * transformation;
        self.0.push(composed);
        self.1.push(transformation);
    }

    pub(super) fn pop(&mut self) {
        let _ = self.0.pop();
        let _ = self.1.pop();
    }

    pub(super) fn clear(&mut self) {
        self.0.clear();
        self.1.clear();
    }
}

/// What the next `start_layer` call opens when it is not a plain clip.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PendingClip {
    Stacking,
}

/// Scoped guard for `iced_animate::settle::set_quads_snap`, restoring the
/// previous thread-local value when a renderer's frame ends or the renderer
/// drops on the entering thread.
#[derive(Debug)]
pub(super) struct QuadsSnapGuard {
    thread: std::thread::ThreadId,
    previous: bool,
}

impl QuadsSnapGuard {
    pub(super) fn enter(snaps: bool) -> Self {
        let previous = iced_animate::settle::replace_quads_snap(snaps);
        Self {
            thread: std::thread::current().id(),
            previous,
        }
    }
}

impl Drop for QuadsSnapGuard {
    fn drop(&mut self) {
        if std::thread::current().id() == self.thread {
            iced_animate::settle::set_quads_snap(self.previous);
        }
    }
}

/// What a clip layer the renderer opened is to a [`Layer`](crate::Layer)'s
/// members: see [`clip_since`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ClipKind {
    /// A clip layer (`with_layer`).
    Clip,
    /// A layer that only stacks (`with_stacking_layer`): no clip.
    Stacking,
}

/// Recording identity and dimensions.
#[derive(Debug)]
pub(super) struct RecordingTarget {
    pub(super) cache: crate::TextureCacheId,
    pub(super) size: Size<u32>,
}

impl RecordingTarget {
    pub(super) fn new(cache: &TextureCache, size: Size<u32>) -> Self {
        Self {
            cache: cache.id(),
            size,
        }
    }
}

/// Deferred layers and transformations temporarily set aside while a pending
/// composition run flushes underneath them.
pub(super) struct SavedOpenings {
    opening: Vec<Opening>,
    transformations: Transformations,
    clips: Vec<(Rectangle, ClipKind)>,
}

/// Shared state owned by both `WgpuRenderer` and `TinySkiaRenderer`.
#[derive(Debug)]
pub(crate) struct RendererCore {
    pub(super) scale_factor: f32,
    /// The transformations inherited from ancestors, composed.
    pub(super) transformations: Transformations,
    /// Whether primitives are drawn or dropped, innermost last; empty is
    /// drawn. See [`TextureRenderer::with_primitives`].
    pub(super) primitives: Vec<bool>,
    /// The clip layers open, each in the renderer's root space, innermost
    /// last; see [`TextureRenderer::clip_since`].
    pub(super) clips: Vec<(Rectangle, ClipKind)>,
    /// The texture this renderer records into, and its size: see
    /// [`TextureRenderer::recording`].
    pub(super) target: Option<RecordingTarget>,
    /// The viewport the renderer was last reset to (`reset`), in its root
    /// logical space: what a frame can show. Raster work is bounded by it
    /// (see [`Self::bounded`]). `None` until the first reset.
    pub(super) viewport: Option<Rectangle>,
    /// Layers and transformations opened but not yet handed to the backend:
    /// see [`Opening`].
    pub(super) opening: Vec<Opening>,
    /// What the next layer opened is, when it is not a plain clip: see
    /// [`TextureRenderer::with_stacking_layer`].
    pub(super) next_kind: Option<PendingClip>,
    /// The target the frame being drawn was begun for, if it was: see
    /// [`TextureRenderer::begin_frame`].
    pub(super) frame: Option<crate::FrameTarget>,
    /// Scoped quad-snapping guard held for the duration of an active frame.
    pub(super) quads_snap: Option<QuadsSnapGuard>,
    /// The explicit frame setup already froze source reads before iced's draw reset.
    pub(super) feedback_begun: bool,
    /// Where the target's first pixel lies in the device grid the renderer
    /// computes in (whole device pixels): see
    /// [`TextureRenderer::record_in_grid`]. Zero but there.
    pub(super) grid: Vector,
    /// The composition run being assembled (`runs.rs`).
    pub(super) run: crate::glass_graph::PendingRun,
    /// Stable identity and retained surface of this renderer's current
    /// backdrop root. A nested recording replaces it with its target.
    pub(super) root: TextureCache,
    /// The current frosted call's rectangle is generated viewport culling,
    /// not authored coverage. Scoped by `draw_frosted_in_viewport`.
    pub(super) frosted_viewport_clip: bool,
    /// Per-frame 3D BSP ordering budget shared across every context ordered in
    /// the frame (including nested recordings and deferred glass segments).
    pub(super) order_budget:
        std::sync::Arc<std::sync::Mutex<iced_animate::transform::scene::Budget>>,
}

impl RendererCore {
    pub(super) fn new(scale_factor: f32) -> Self {
        Self {
            scale_factor,
            transformations: Transformations::default(),
            primitives: Vec::new(),
            clips: Vec::new(),
            target: None,
            viewport: None,
            opening: Vec::new(),
            next_kind: None,
            frame: None,
            quads_snap: None,
            feedback_begun: false,
            grid: Vector::ZERO,
            run: crate::glass_graph::PendingRun::default(),
            root: TextureCache::new(),
            frosted_viewport_clip: false,
            order_budget: std::sync::Arc::new(std::sync::Mutex::new(
                iced_animate::transform::scene::Budget::default(),
            )),
        }
    }

    pub(super) fn order_budget(&self) -> iced_animate::transform::scene::Budget {
        *self
            .order_budget
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub(super) fn set_order_budget(&self, budget: iced_animate::transform::scene::Budget) {
        *self
            .order_budget
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = budget;
    }

    /// `clip` (current space) within every iced layer open now,
    /// so that a run element keeps the cut the layers make when the
    /// run is stored after they close. `None` when nothing remains.
    pub(super) fn run_clip(&self, clip: Rectangle, viewport_clip: bool) -> Option<Rectangle> {
        let current = Affine::from(self.transformations.current());
        let back = current.inverse()?;
        // A retained-scene viewport is explicitly tagged at its
        // source; never infer this from equal rectangles. It only
        // bounds allocation/culling, so it cannot add an edge ramp
        // to a pixel at a recording boundary. Build it from the
        // canonical device target and grow it by the one-pixel
        // support of the area edge; `shown_device` still cuts the
        // computed raster exactly. Authored clips remain below.
        let clip = if viewport_clip {
            let to_device = Affine::with_scale(self.scale_factor, self.scale_factor) * current;
            to_device
                .inverse()?
                .map_bounds(self.shown_device()?.expand(1.0))?
        } else {
            clip
        };
        self.clips.iter().try_fold(clip, |clip, (root, _)| {
            clip.intersection(&back.map_bounds(*root)?)
        })
    }

    /// Marks the next layer opened as a stacking one.
    pub(super) fn mark_stacking(&mut self) {
        self.next_kind = Some(PendingClip::Stacking);
    }

    /// Sets aside layers and transformations opened since the last backend
    /// draw so a run's store lands underneath whatever is drawn inside them
    /// (finish pass RUNSON: `layers` `a_live_member_updates_without_its_parent`).
    pub(super) fn suspend_openings(&mut self) -> Option<SavedOpenings> {
        if self.opening.is_empty() {
            return None;
        }
        let opening = std::mem::take(&mut self.opening);
        let queued_transformations = opening
            .iter()
            .filter(|o| matches!(o, Opening::Transformation(_)))
            .count();
        let queued_layers = opening.len() - queued_transformations;
        let transformations = self.transformations.clone();
        let clips = self.clips.clone();
        let kept = self
            .transformations
            .0
            .len()
            .saturating_sub(queued_transformations);
        self.transformations.0.truncate(kept);
        self.transformations.1.truncate(kept);
        let kept = self.clips.len().saturating_sub(queued_layers);
        self.clips.truncate(kept);
        Some(SavedOpenings {
            opening,
            transformations,
            clips,
        })
    }

    /// Restores the openings previously set aside by [`Self::suspend_openings`].
    pub(super) fn restore_openings(&mut self, saved: Option<SavedOpenings>) {
        if let Some(saved) = saved {
            debug_assert!(self.opening.is_empty(), "a run's store left a layer open");
            self.opening = saved.opening;
            self.transformations = saved.transformations;
            self.clips = saved.clips;
        }
    }

    /// Hands every queued opening to `inner` before a backend draw.
    pub(super) fn drain_openings(&mut self, inner: &mut impl renderer::Renderer) {
        for opening in self.opening.drain(..) {
            match opening {
                Opening::Layer(bounds) => inner.start_layer(bounds),
                Opening::Transformation(transformation) => {
                    inner.start_transformation(transformation);
                }
            }
        }
    }

    /// Whether primitives reach the backend; see
    /// [`TextureRenderer::with_primitives`].
    pub(super) fn draws(&self) -> bool {
        self.primitives.last().copied().unwrap_or(true)
    }

    /// Keeps `command` in the display list being captured, if one
    /// is; returns whether it did. Nothing is kept while primitives
    /// are dropped.
    pub(super) fn keep<P, F>(
        &self,
        capture: &mut [crate::display_list::Captured<P, F>],
        command: impl FnOnce() -> crate::display_list::Command<P, F>,
    ) -> bool {
        if !self.draws() {
            return capture.last().is_some();
        }
        match capture.last_mut() {
            Some(list) => {
                list.commands.push(command());
                true
            }
            None => false,
        }
    }

    /// Keeps a structural `command` (a layer or a transformation
    /// opened or closed) in the display list being captured, if one
    /// is, whether or not primitives are dropped: drawing enabled
    /// again inside the scope must replay inside it. Returns
    /// whether it did.
    pub(super) fn keep_structure<P, F>(
        capture: &mut [crate::display_list::Captured<P, F>],
        command: crate::display_list::Command<P, F>,
    ) -> bool {
        match capture.last_mut() {
            Some(list) => {
                list.commands.push(command);
                true
            }
            None => false,
        }
    }

    /// Moves `value` into the display list being captured when drawing is
    /// enabled, returning `None`; otherwise returns `Some(value)` unchanged.
    pub(super) fn keep_owned<T, P, F>(
        &self,
        capture: &mut [crate::display_list::Captured<P, F>],
        value: T,
        command: impl FnOnce(T) -> crate::display_list::Command<P, F>,
    ) -> Option<T> {
        match capture.last_mut() {
            Some(list) if self.draws() => {
                list.commands.push(command(value));
                None
            }
            _ => Some(value),
        }
    }

    /// For a call that cannot be kept in a display list: marks the
    /// list being captured as not replayable. Returns whether the
    /// call is done with (dropped from the list); otherwise it is
    /// drawn now.
    pub(super) fn unkeepable<P, F>(capture: &mut [crate::display_list::Captured<P, F>]) -> bool {
        match capture.last_mut() {
            Some(list) => {
                list.replayable = false;
                true
            }
            None => false,
        }
    }

    /// Whether a raster may run now: whether the renderer knows the
    /// target it draws for.
    ///
    /// A raster — the software gradient, composite,
    /// pane of glass and 3D context, and the `wgpu` gradient, composite, pane
    /// of glass and 3D context primitives — is placed in device pixels, at the
    /// renderer's scale, and computes only what the frame's target can show:
    /// the texture it records into, or the viewport the renderer was reset to
    /// (by [`TextureRenderer::begin_frame`], which also adopts the target's
    /// scale, or by a `reset`). A renderer that knows neither draws no raster:
    /// each is an explicit error, logged and counted
    /// (`testing::unbounded_rasters`), never a crop and never an unbounded
    /// raster. Nothing waits for the present: every draw reads its inputs —
    /// textures, clips, transformations, opacity — when it is drawn, so a
    /// cache recorded again later in the frame leaves it as it was (on `wgpu`
    /// the record writes a new texture while a draw of the frame still reads
    /// the old one: `WgpuCacheStore::reusable`).
    pub(super) fn bounded(&self) -> bool {
        if self.target.is_some() || self.viewport.is_some() {
            return true;
        }
        log::error!(
            "a raster was drawn for a target whose size and scale are not known (a \
             renderer neither reset nor begun with `TextureRenderer::begin_frame`): it \
             is not drawn"
        );
        crate::diagnostics::count(&crate::diagnostics::gpu().unbounded_rasters);
        false
    }

    /// Non-mutating validation of the target/scale check performed by
    /// `finish_frame`. Allows a compositor to distinguish a target/scale
    /// mismatch from a transient surface acquire failure before committing
    /// irreversible frame/publication boundary state.
    #[cfg(feature = "wgpu")]
    pub(super) fn check_frame(
        &self,
        physical: Size<u32>,
        scale_factor: f32,
    ) -> Result<(), crate::FrameError> {
        Self::validate_frame_target(self.frame, self.scale_factor, physical, scale_factor)
    }

    /// Checks `physical`/`scale_factor` against the frame target `begun` (or
    /// `drawn` when no explicit frame was begun).
    pub(super) fn validate_frame_target(
        begun: Option<crate::FrameTarget>,
        drawn: f32,
        physical: Size<u32>,
        scale_factor: f32,
    ) -> Result<(), crate::FrameError> {
        let requested = match crate::FrameTarget::new(physical, scale_factor) {
            Ok(requested) => requested,
            // An empty target shows nothing, so nothing wrongly
            // scaled — unless the frame was drawn at another scale.
            Err(crate::FrameError::EmptyTarget(_)) if begun.is_none() => {
                return if drawn == scale_factor {
                    Ok(())
                } else {
                    Err(crate::FrameError::ScaleMismatch {
                        drawn,
                        requested: scale_factor,
                    })
                };
            }
            Err(error) => return Err(error),
        };
        match begun {
            Some(begun) if begun != requested => {
                Err(crate::FrameError::TargetMismatch { begun, requested })
            }
            None if drawn != scale_factor => Err(crate::FrameError::ScaleMismatch {
                drawn,
                requested: scale_factor,
            }),
            _ => Ok(()),
        }
    }

    pub(super) fn enter_quads_snap(&mut self, snaps: bool) {
        if self.quads_snap.is_none() {
            self.quads_snap = Some(QuadsSnapGuard::enter(snaps));
        } else {
            iced_animate::settle::set_quads_snap(snaps);
        }
    }

    pub(super) fn reset_state(&mut self, new_bounds: Rectangle) {
        self.viewport = Some(new_bounds);
        // What was pending belongs to the frame being reset away.
        self.run = crate::glass_graph::PendingRun::default();
        self.transformations.clear();
        self.primitives.clear();
        self.clips.clear();
        self.opening.clear();
        self.set_order_budget(iced_animate::transform::scene::Budget::default());
    }

    /// The device pixels the frame can show: the viewport the
    /// renderer was reset to, within the texture it records into —
    /// in the device grid the renderer computes in (`grid`).
    /// `None` until a reset, or when they do not meet.
    pub(super) fn shown_device(&self) -> Option<Rectangle> {
        let viewport = self.viewport?;
        let s = self.scale_factor;
        let device = Rectangle::new(
            Point::new(viewport.x * s, viewport.y * s),
            Size::new(viewport.width * s, viewport.height * s),
        );
        let shown = match &self.target {
            Some(target) => device.intersection(&Rectangle::with_size(Size::new(
                target.size.width as f32,
                target.size.height as f32,
            )))?,
            None => device,
        };
        // Whole pixels added to whole or clamped edges: exact.
        Some(Rectangle::new(
            Point::new(shown.x + self.grid.x, shown.y + self.grid.y),
            shown.size(),
        ))
    }

    /// Starts the drawing of a recording `record_in_grid` opened:
    /// the renderer computes every device position in a grid whose
    /// pixel `grid` is the target's first, and `iced` places what
    /// it is handed back in the target's own pixels, moved by the
    /// whole pixels `grid` (see [`TextureRenderer::record_in_grid`]).
    pub(super) fn enter_grid(&mut self, grid: (i32, i32), inner: &mut impl renderer::Renderer) {
        self.grid = Vector::new(grid.0 as f32, grid.1 as f32);
        if self.grid != Vector::ZERO {
            let s = self.scale_factor;
            inner.start_transformation(Transformation::translate(
                -self.grid.x / s,
                -self.grid.y / s,
            ));
        }
    }

    /// Ends the backend grid translation started by [`Self::enter_grid`].
    pub(super) fn leave_grid(&self, inner: &mut impl renderer::Renderer) {
        if self.grid != Vector::ZERO {
            inner.end_transformation();
        }
    }

    pub(super) fn take_layer_kind<P, F>(
        &mut self,
        bounds: Rectangle,
    ) -> (ClipKind, crate::display_list::Command<P, F>) {
        match self.next_kind.take() {
            None => (
                ClipKind::Clip,
                crate::display_list::Command::StartLayer(bounds),
            ),
            Some(PendingClip::Stacking) => (
                ClipKind::Stacking,
                crate::display_list::Command::StartStackingLayer(bounds),
            ),
        }
    }

    pub(super) fn push_layer<P, F>(
        &mut self,
        bounds: Rectangle,
        kind: ClipKind,
        capture: &mut [crate::display_list::Captured<P, F>],
        command: crate::display_list::Command<P, F>,
    ) {
        let root = bounds * self.transformations.current();
        self.clips.push((root, kind));
        if !Self::keep_structure(capture, command) {
            self.opening.push(Opening::Layer(bounds));
        }
    }

    /// Pops a layer. Returns `true` only on an unexpected mismatched opening
    /// that requires flushing through `drawing()`.
    pub(super) fn pop_layer<P, F>(
        &mut self,
        capture: &mut [crate::display_list::Captured<P, F>],
        inner: &mut impl renderer::Renderer,
    ) -> bool {
        let _ = self.clips.pop();
        if !Self::keep_structure(capture, crate::display_list::Command::EndLayer) {
            // Nothing drawn since it opened: it never reaches the backend.
            match self.opening.pop() {
                Some(Opening::Layer(_)) => {}
                Some(opening) => {
                    debug_assert!(false, "a layer ends inside {opening:?}");
                    self.opening.push(opening);
                    return true;
                }
                None => inner.end_layer(),
            }
        }
        false
    }

    pub(super) fn push_transformation<P, F>(
        &mut self,
        transformation: Transformation,
        capture: &mut [crate::display_list::Captured<P, F>],
        inner: &mut impl renderer::Renderer,
    ) {
        // No run boundary: the run keeps its own space.
        self.transformations.push(transformation);
        if !Self::keep_structure(
            capture,
            crate::display_list::Command::StartTransformation(transformation),
        ) {
            if self.opening.is_empty() {
                inner.start_transformation(transformation);
            } else {
                self.opening.push(Opening::Transformation(transformation));
            }
        }
    }

    /// Pops a transformation. Returns `true` only on an unexpected mismatched
    /// opening that requires flushing through
    /// `drawing()`.
    pub(super) fn pop_transformation<P, F>(
        &mut self,
        capture: &mut [crate::display_list::Captured<P, F>],
        inner: &mut impl renderer::Renderer,
    ) -> bool {
        // No run boundary: the run keeps its own space.
        self.transformations.pop();
        if !Self::keep_structure(capture, crate::display_list::Command::EndTransformation) {
            match self.opening.pop() {
                Some(Opening::Transformation(_)) => {}
                Some(opening) => {
                    debug_assert!(false, "a transformation ends inside {opening:?}");
                    self.opening.push(opening);
                    return true;
                }
                None => inner.end_transformation(),
            }
        }
        false
    }

    /// Accounts for a quad (snapped/unsnapped counters and capture). Returns
    /// `true` when the caller should forward the quad to the backend.
    pub(super) fn record_quad<P, F>(
        &self,
        quad: renderer::Quad,
        background: Background,
        capture: &mut [crate::display_list::Captured<P, F>],
    ) -> bool {
        // Kept or drawn soft-edged where snapping is on.
        let unsnapped = !quad.snap && renderer::Quad::default().snap;
        if self.keep(capture, || {
            crate::display_list::Command::Quad(quad, background)
        }) {
            QUADS.with(|count| count.set(count.get() + 1));
            if unsnapped {
                UNSNAPPED.with(|count| count.set(count.get() + 1));
            }
            return false;
        }
        if self.draws() {
            QUADS.with(|count| count.set(count.get() + 1));
            if unsnapped {
                UNSNAPPED.with(|count| count.set(count.get() + 1));
            }
            return true;
        }
        false
    }

    pub(super) fn recording(&self) -> Option<(crate::TextureCacheId, Size<u32>)> {
        self.target
            .as_ref()
            .map(|target| (target.cache, target.size))
    }

    pub(super) fn clip_since(&self, depth: usize) -> Option<Rectangle> {
        clip_since(&self.clips, depth)
    }
}

/// Counts a software raster the software texture limit refuses
/// (`testing::oversized_rasters`); the caller logs it as an error.
#[cfg(feature = "tiny-skia")]
pub(super) fn oversized_raster() {
    #[cfg(any(test, feature = "internal-testing"))]
    crate::diagnostics::local(|local| {
        local
            .oversized_rasters
            .set(local.oversized_rasters.get().saturating_add(1));
    });
}

/// Notes a frame ended for a target it was not drawn for, and so neither
/// presented nor captured: logged, and counted for
/// `testing::frame_mismatches`.
pub(crate) fn frame_mismatch(error: &crate::FrameError) {
    log::warn!("frame not shown: {error}");
    crate::diagnostics::count(&crate::diagnostics::gpu().frame_mismatches);
}

/// Notes a `wgpu` primitive drawn over `device` (device pixels) for
/// `testing::take_widest_primitive`.
#[cfg(feature = "wgpu")]
pub(super) fn note_primitive(device: Rectangle) {
    #[cfg(not(any(test, feature = "internal-testing")))]
    let _ = device;
    #[cfg(any(test, feature = "internal-testing"))]
    crate::diagnostics::local(|local| {
        let widest = local.widest_primitive.get();
        local
            .widest_primitive
            .set(widest.max(device.width).max(device.height));
    });
}

/// The intersection of the clip layers opened past `depth`, in root space —
/// every layer but the stacking ones (`with_stacking_layer`); `None` when none
/// is.
pub(super) fn clip_since(clips: &[(Rectangle, ClipKind)], depth: usize) -> Option<Rectangle> {
    clips
        .get(depth..)?
        .iter()
        .filter_map(|(clip, kind)| match kind {
            ClipKind::Clip => Some(*clip),
            ClipKind::Stacking => None,
        })
        .reduce(|a, b| {
            a.intersection(&b)
                .unwrap_or(Rectangle::new(a.position(), Size::ZERO))
        })
}

/// A composite's own clip (`clip.rs`), in the renderer's current space,
/// carried into device pixels: its half-planes and its bounds. No clip is no
/// half-plane over everything; `None` when the clip is degenerate, so that
/// nothing is drawn.
pub(super) fn device_clip(
    inherited: &Transformations,
    scale_factor: f32,
    clip: Option<crate::clip::ClipPolygon>,
) -> Option<(Vec<[f32; 3]>, Rectangle)> {
    let Some(clip) = clip else {
        let everything = Rectangle::new(Point::new(-1e9, -1e9), Size::new(2e9, 2e9));
        return Some((Vec::new(), everything));
    };
    let to_device =
        Affine::with_scale(scale_factor, scale_factor) * Affine::from(inherited.current());
    let device = clip.map_affine(to_device)?;
    Some((device.half_planes(), device.bounds()))
}

/// `rect` grown outwards to whole pixels.
pub(super) fn whole_pixels(rect: Rectangle) -> Rectangle {
    let (left, top) = (rect.x.floor(), rect.y.floor());
    let (right, bottom) = ((rect.x + rect.width).ceil(), (rect.y + rect.height).ceil());
    Rectangle::new(Point::new(left, top), Size::new(right - left, bottom - top))
}

/// Whether `size` is past the simulated maximum texture side, if any: see
/// `testing::simulate_max_texture_size` (a setting of the drawing thread).
pub(super) fn past_simulated_limit(size: Size<u32>) -> bool {
    crate::diagnostics::settings()
        .max_texture_size
        .is_some_and(|max| size.width.max(1) > max || size.height.max(1) > max)
}

/// Whether tiles are forced on for `size`: see `testing::force_tiles` (a
/// setting of the drawing thread).
pub(super) fn tiles_forced(size: Size<u32>) -> bool {
    crate::diagnostics::settings().force_tiles
        && (size.width as f32 > crate::node::TILE_TEXELS
            || size.height as f32 > crate::node::TILE_TEXELS)
}

/// The logical-to-device map of a renderer: `d = p·scale + offset`, from
/// the inherited transformation (iced's are scale and translation) and the
/// device scale factor.
pub(super) fn device_map(transformation: Transformation, scale_factor: f32) -> (f32, [f32; 2]) {
    let translation = transformation.translation();
    (
        transformation.scale_factor() * scale_factor,
        [translation.x * scale_factor, translation.y * scale_factor],
    )
}

/// Exact `f64` device mapping `(scale, offset)` for `transformation` at
/// `scale_factor`, preserving sub-pixel precision at far scrolled coordinates.
pub(super) fn device_map_f64(transformation: Transformation, scale_factor: f32) -> (f64, [f64; 2]) {
    let sf = f64::from(scale_factor);
    let translation = transformation.translation();
    (
        f64::from(transformation.scale_factor()) * sf,
        [f64::from(translation.x) * sf, f64::from(translation.y) * sf],
    )
}

/// Computes `(device, visible_pixels)` for `paint` under `transformation` in
/// full `f64` precision, clipping against `paint.visible()`, open renderer
/// clips, the recording target, and the viewport.
pub(super) fn decoration_visible_pixels(
    core: &RendererCore,
    paint: &crate::DecorationPaint,
    transformation: Transformation,
) -> Option<(crate::decoration_paint::Device, [i32; 4])> {
    let (scale64, offset64) = device_map_f64(transformation, core.scale_factor);
    let device = paint.device_f64(scale64, offset64)?;
    let mut device_pixels = device.pixels;
    if let Some(visible) = paint.visible() {
        let vis_pixels =
            crate::decoration_paint::visible_rect_to_pixels(visible, scale64, offset64)?;
        device_pixels = crate::gradient::intersect(device_pixels, vis_pixels)?;
    }
    let target = core.target.as_ref().map(|target| target.size);
    let pixels = visible_device_pixels(
        device_pixels,
        None,
        &core.clips,
        target,
        core.viewport,
        core.grid,
        scale64 as f32,
        [offset64[0] as f32, offset64[1] as f32],
        core.scale_factor,
    )?;
    Some((device, pixels))
}

/// The device pixels a paint may touch: its own pixels within every open
/// clip, the recording target, the viewport the renderer was reset to and
/// the widget's visible area. The viewport bounds what is drawn directly
/// (into no texture) as the target bounds a recording: a paint billions of
/// pixels across rasterises only what a frame can show.
#[allow(clippy::too_many_arguments)] // one paint's placement and every bound on it
pub(super) fn visible_device_pixels(
    mut pixels: [i32; 4],
    visible: Option<Rectangle>,
    clips: &[(Rectangle, ClipKind)],
    target: Option<Size<u32>>,
    viewport: Option<Rectangle>,
    grid: Vector,
    scale: f32,
    offset: [f32; 2],
    scale_factor: f32,
) -> Option<[i32; 4]> {
    use crate::gradient::{device_rect, intersect};
    let grid_offset = [grid.x, grid.y];
    if let Some(viewport) = viewport {
        pixels = intersect(pixels, device_rect(viewport, scale_factor, grid_offset))?;
    }
    for (clip, _) in clips {
        pixels = intersect(pixels, device_rect(*clip, scale_factor, [0.0, 0.0]))?;
    }
    if let Some(size) = target {
        let gx = grid.x.round() as i32;
        let gy = grid.y.round() as i32;
        let side = |v: u32| i32::try_from(v).unwrap_or(i32::MAX);
        pixels = intersect(
            pixels,
            [
                gx,
                gy,
                gx.saturating_add(side(size.width)),
                gy.saturating_add(side(size.height)),
            ],
        )?;
    }
    if let Some(visible) = visible {
        pixels = intersect(pixels, device_rect(visible, scale, offset))?;
    }
    Some(pixels)
}

/// [`visible_device_pixels`] for a [`crate::gradient::Device`].
#[allow(clippy::too_many_arguments)] // one paint's placement and every bound on it
pub(super) fn visible_pixels(
    device: &crate::gradient::Device,
    visible: Option<Rectangle>,
    clips: &[(Rectangle, ClipKind)],
    target: Option<Size<u32>>,
    viewport: Option<Rectangle>,
    scale: f32,
    offset: [f32; 2],
    scale_factor: f32,
) -> Option<[i32; 4]> {
    visible_device_pixels(
        device.pixels,
        visible,
        clips,
        target,
        viewport,
        Vector::ZERO,
        scale,
        offset,
        scale_factor,
    )
}

/// Internal hooks needed to replay a captured [`crate::DisplayList`] into a
/// concrete renderer half.
pub(super) trait ReplayTarget:
    renderer::Renderer
    + text::Renderer
    + iced_graphics::text::Renderer
    + mesh::Renderer
    + TextureRenderer
    + SnapshotRenderer
    + crate::GradientRenderer
    + crate::DecorationRenderer
where
    <Self as text::Renderer>::Paragraph: Clone + 'static,
    <Self as text::Renderer>::Font: Clone + 'static,
{
    fn note_direct_reader_replay(&mut self);
    fn mark_stacking_layer(&mut self);
    #[cfg(feature = "svg")]
    fn replay_svg(&mut self, svg: iced_core::Svg, bounds: Rectangle, clip: Rectangle);
    fn replay_image(
        &mut self,
        image: image::Image<image::Handle>,
        bounds: Rectangle,
        clip: Rectangle,
    );
}

/// [`TextureRenderer::replay`] for one backend half: every kept call drawn again.
pub(super) fn replay_display_list<R>(renderer: &mut R, list: &crate::DisplayList) -> bool
where
    R: ReplayTarget,
    <R as text::Renderer>::Paragraph: Clone + 'static,
    <R as text::Renderer>::Font: Clone + 'static,
{
    use crate::display_list::{CapturedPayload, Command};

    match list.payload::<CapturedPayload<R::Paragraph, R::Font>>() {
        Some(payload) if payload.backend == renderer.backend() => {
            if list.directly_reads() || payload.direct_reader {
                renderer.note_direct_reader_replay();
            }
            for command in &payload.commands {
                match command.clone() {
                    Command::StartLayer(bounds) => renderer.start_layer(bounds),
                    Command::StartStackingLayer(bounds) => {
                        renderer.mark_stacking_layer();
                        renderer.start_layer(bounds);
                    }
                    Command::EndLayer => renderer.end_layer(),
                    Command::StartTransformation(t) => renderer.start_transformation(t),
                    Command::EndTransformation => renderer.end_transformation(),
                    Command::Quad(quad, background) => renderer.fill_quad(quad, background),
                    Command::Paragraph(paragraph, position, color, clip) => {
                        text::Renderer::fill_paragraph(renderer, &paragraph, position, color, clip);
                    }
                    Command::Text(text, position, color, clip) => {
                        text::Renderer::fill_text(renderer, text, position, color, clip);
                    }
                    Command::Raw(raw) => iced_graphics::text::Renderer::fill_raw(renderer, raw),
                    Command::Mesh(mesh) => mesh::Renderer::draw_mesh(renderer, mesh),
                    Command::MeshCache(cache) => {
                        mesh::Renderer::draw_mesh_cache(renderer, cache);
                    }
                    #[cfg(feature = "svg")]
                    Command::Svg(svg, bounds, clip) => {
                        renderer.replay_svg(svg, bounds, clip);
                    }
                    Command::Image(image, bounds, clip) => {
                        renderer.replay_image(image, bounds, clip);
                    }
                    Command::Cached(cache, bounds, content, clip, composite) => {
                        renderer.draw_cached(&cache, bounds, content, clip, composite);
                    }
                    Command::Frosted(
                        source,
                        bounds,
                        clip,
                        transform,
                        opacity,
                        frost,
                        viewport_clip,
                    ) => {
                        if viewport_clip {
                            renderer.draw_frosted_in_viewport(
                                &source, bounds, clip, transform, opacity, frost,
                            );
                        } else {
                            renderer.draw_frosted(&source, bounds, clip, transform, opacity, frost);
                        }
                    }
                    Command::FrostedSnapshot(input, bounds, clip, transform, opacity, frost) => {
                        renderer
                            .draw_frosted_snapshot(&input, bounds, clip, transform, opacity, frost);
                    }
                    Command::Context(planes, clip) => renderer.draw_context(&planes, clip),
                    Command::Gradient(paint, cache) => {
                        crate::GradientRenderer::draw_gradient(renderer, &paint, &cache);
                    }
                    Command::Decoration(paint, cache) => {
                        crate::DecorationRenderer::draw_decoration(renderer, &paint, &cache);
                    }
                    Command::BoxShadow(paint, cache) => {
                        renderer.draw_box_shadow(&paint, &cache);
                    }
                }
            }
            true
        }
        _ => false,
    }
}
